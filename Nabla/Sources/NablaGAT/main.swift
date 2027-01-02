// github.com/pytorch/examples/gat: a two layer graph attention network that classifies the
// papers of the Cora citation graph, with the defaults of main.py (the 8 heads averaged).
//
//   scripts/swiftw run NablaGAT -c release      # NABLA_EPOCHS, default 300
//
// main.py scores all 2708 x 2708 pairs for each head and then masks the pairs that are not
// edges. Their attention is zero, so this computes the same numbers over the edges only.
//
// NABLA_CORA names the folder with cora.content and cora.cites. The split and the initial
// weights come from seed 13, but not from PyTorch's generator, so the numbers differ a little.
import Foundation
import ExampleSupport
import Nabla

useGPUByDefault()

/// The edges `rows[k] <- columns[k]`: node `rows[k]` attends to node `columns[k]`.
struct Graph {
  var nodes: Int
  var rows: [Int32]
  var columns: [Int32]
}

/// A graph attention layer that averages its heads.
@Model
struct GraphAttentionLayer {
  /// `[inputs, heads * hidden]`.
  var weight: Tensor<Float>
  /// `[heads, 2 * hidden, 1]`: the half for the attending node, then for the attended one.
  var attention: Tensor<Float>
  var dropout: Dropout
  @noDerivative let heads: Int
  @noDerivative let hidden: Int
  @noDerivative let slope: Float

  init(
    inputs: Int, outputs: Int, heads: Int, dropout rate: Float, slope: Float, seed: UInt64,
    using generator: inout SeededGenerator
  ) {
    // Xavier normal. For the 3 axis tensor PyTorch takes fan in 2 * hidden and fan out heads.
    weight = .randomNormal(
      [inputs, outputs * heads],
      standardDeviation: (2 / Double(inputs + outputs * heads)).squareRoot(), using: &generator)
    attention = .randomNormal(
      [heads, 2 * outputs, 1], standardDeviation: (2 / Double(2 * outputs + heads)).squareRoot(),
      using: &generator)
    dropout = Dropout(rate: rate, seed: seed)
    self.heads = heads
    hidden = outputs
    self.slope = slope
  }

  /// `[nodes, inputs]` to `[nodes, hidden]`.
  @differentiable(reverse, wrt: (self, input))
  func callAsFunction(_ input: Tensor<Float>, graph: Graph, mode: Mode) -> Tensor<Float> {
    let (nodes, edges) = withoutDerivative(at: (graph.nodes, graph.rows.count))
    let transformed = dropout(matmul(input, weight), mode: mode)
      .reshaped(to: [nodes, heads, hidden])

    // e_ij = LeakyReLU(a^T [Wh_i || Wh_j]), `[edges, heads]`.
    let sourceWeights = attention.slice(0..<hidden, axis: 1).reshaped(to: [1, heads, hidden])
    let targetWeights = attention.slice(hidden..<2 * hidden, axis: 1)
      .reshaped(to: [1, heads, hidden])
    let source = (transformed * sourceWeights).sum(axes: [2])
    let target = (transformed * targetWeights).sum(axes: [2])
    let scores = (source.rows(graph.rows) + target.rows(graph.columns)).leakyRelu(slope: slope)

    // Softmax over the neighbours of each node.
    let largest = withoutDerivative(
      at: withoutDerivative(at: scores).segmentMax(graph.rows, count: nodes))
    let powers = (scores - largest.rows(graph.rows)).exp()
    let totals = powers.segmentSum(graph.rows, count: nodes)
    let weights = dropout(powers / totals.rows(graph.rows), mode: mode)

    let messages = weights.reshaped(to: [edges, heads, 1]) * transformed.rows(graph.columns)
    let gathered = messages.reshaped(to: [edges, heads * hidden])
      .segmentSum(graph.rows, count: nodes)
    return gathered.reshaped(to: [nodes, heads, hidden]).mean(axes: [1])
  }
}

@Model
struct GAT {
  var gat1: GraphAttentionLayer
  var gat2: GraphAttentionLayer

  /// Log probabilities of the classes of every node.
  @differentiable(reverse, wrt: self)
  func callAsFunction(_ features: Tensor<Float>, graph: Graph, mode: Mode) -> Tensor<Float> {
    let hidden = gat1(features, graph: graph, mode: mode).elu()
    return gat2(hidden, graph: graph, mode: mode).logSoftmax()
  }
}

struct Cora {
  /// `[nodes, words]`, each row summing to 1.
  var features: Tensor<Float>
  var labels: [Int32]
  var classes: Int
  /// The citations, directed as in cora.cites, and a self loop for every node.
  var graph: Graph
}

func loadCora() -> Cora {
  let directory = URL(
    filePath: ProcessInfo.processInfo.environment["NABLA_CORA"]
      ?? NSHomeDirectory() + "/Library/Caches/Nabla/cora/cora")
  func lines(_ name: String) -> [[Substring]] {
    guard let text = try? String(contentsOf: directory.appending(path: name), encoding: .utf8)
    else {
      print("Cora is missing: there is no \(directory.appending(path: name).path).")
      exit(1)
    }
    return text.split(whereSeparator: \.isNewline).map { $0.split(whereSeparator: \.isWhitespace) }
  }

  // One paper per line: its id, a 0 or 1 for each word, and its class.
  let content = lines("cora.content")
  let nodes = content.count
  let words = content[0].count - 2
  let names = Set(content.map { String($0[$0.count - 1]) }).sorted()
  var features: [Float] = []
  features.reserveCapacity(nodes * words)
  var labels: [Int32] = []
  var positions: [Int: Int] = [:]
  for (node, fields) in content.enumerated() {
    positions[Int(fields[0])!] = node
    let row = fields[1..<fields.count - 1].map { Float($0)! }
    let total = row.reduce(0, +)
    features += row.map { total == 0 ? 0 : $0 / total }
    labels.append(Int32(names.firstIndex(of: String(fields[fields.count - 1]))!))
  }

  // An edge listed twice, or a self citation, counts once, as `adj_mat > 0` does.
  var neighbours = (0..<nodes).map { Set([$0]) }
  for edge in lines("cora.cites") {
    neighbours[positions[Int(edge[0])!]!].insert(positions[Int(edge[1])!]!)
  }
  var graph = Graph(nodes: nodes, rows: [], columns: [])
  for (node, list) in neighbours.enumerated() {
    for neighbour in list.sorted() {
      graph.rows.append(Int32(node))
      graph.columns.append(Int32(neighbour))
    }
  }

  return Cora(
    features: Tensor(shape: [nodes, words], values: features), labels: labels, classes: names.count,
    graph: graph)
}

func run(epochs: Int) {
  let (learningRate, l2, dropoutRate): (Float, Float, Float) = (0.005, 5e-4, 0.6)
  let (hiddenSize, heads) = (64, 8)
  let printEvery = 20

  print("Dataset already downloaded...")
  print("Loading dataset...")
  let cora = loadCora()
  var generator = SeededGenerator(seed: 13)
  var order = (0..<cora.labels.count).map { Int32($0) }
  order.shuffle(using: &generator)
  let testNodes = Array(order[..<1200])
  let validationNodes = Array(order[1200..<1600])
  let trainNodes = Array(order[1600...])

  func labels(_ nodes: [Int32]) -> Tensor<Int32> {
    Tensor(shape: [nodes.count], values: nodes.map { cora.labels[Int($0)] })
  }
  let trainLabels = labels(trainNodes)

  var model = GAT(
    gat1: GraphAttentionLayer(
      inputs: cora.features.shape[1], outputs: hiddenSize, heads: heads, dropout: dropoutRate,
      slope: 0.2, seed: 1, using: &generator),
    gat2: GraphAttentionLayer(
      inputs: hiddenSize, outputs: cora.classes, heads: 1, dropout: dropoutRate, slope: 0.2,
      seed: 2, using: &generator))
  var optimizer = Adam(for: model, learningRate: learningRate)

  /// The mean loss and the accuracy on `nodes`.
  func test(_ nodes: [Int32]) -> (loss: Float, accuracy: Float) {
    let output = model(cora.features, graph: cora.graph, mode: .inference).rows(nodes)
    let targets = labels(nodes)
    let correct = zip(output.argmax(axis: 1).values, targets.values).filter { $0 == $1 }.count
    return (nllLoss(output, labels: targets).item(), Float(correct) / Float(nodes.count))
  }

  for epoch in stride(from: 1, through: epochs, by: 1) {
    let started = Date()
    var grads = gradient(at: model) { model in
      nllLoss(
        model(cora.features, graph: cora.graph, mode: .training).rows(trainNodes),
        labels: trainLabels
      ).item()
    }
    // L2 added to the gradient, as torch.optim.Adam does it. Nabla's `weightDecay` is AdamW.
    grads.combine(model.parameterValues) { g, value in g = g + value * l2 }
    optimizer.update(&model, with: grads)

    let train = test(trainNodes)
    let validation = test(validationNodes)
    board.scalar("loss/train", train.loss, step: epoch)
    board.scalar("loss/validation", validation.loss, step: epoch)
    board.scalar("accuracy/validation", validation.accuracy, step: epoch)
    if epoch % printEvery == 0 {
      print(
        String(
          format:
            "Epoch: %04d (%.4fs) loss_train: %.4f acc_train: %.4f loss_val: %.4f acc_val: %.4f",
          epoch, Date().timeIntervalSince(started), train.loss, train.accuracy, validation.loss,
          validation.accuracy))
    }
  }

  let result = test(testNodes)
  print(String(format: "Test set results: loss %.4f accuracy %.4f", result.loss, result.accuracy))
}

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("GAT")
nonisolated(unsafe) var globalStep = 0
let environment = ProcessInfo.processInfo.environment
let epochs = environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 300
// The GPU unless NABLA_DEVICE says otherwise.
let device =
  environment["NABLA_DEVICE"] == nil && Compute.isGPUAvailable ? Device.gpu : Compute.device
print("Using \(device.rawValue) device")
Compute.$device.withValue(device) { run(epochs: epochs) }
