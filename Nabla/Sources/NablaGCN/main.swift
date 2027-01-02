// github.com/pytorch/examples/gcn: a two layer graph convolutional network that classifies the
// papers of the Cora citation graph, with the defaults of main.py (no bias terms).
//
//   scripts/swiftw run NablaGCN -c release      # NABLA_EPOCHS, default 200
//
// NABLA_CORA names the folder with cora.content and cora.cites. The split and the initial
// weights come from seed 42, but not from PyTorch's generator, so the numbers differ a little.
import Foundation
import ExampleSupport
import Nabla

useGPUByDefault()

@Model
struct GraphConv {
  var kernel: Tensor<Float>

  init(inputs: Int, outputs: Int, using generator: inout SeededGenerator) {
    // Xavier normal.
    kernel = .randomNormal(
      [inputs, outputs], standardDeviation: (2 / Double(inputs + outputs)).squareRoot(),
      using: &generator)
  }

  /// `adjacency` is the normalized `[nodes, nodes]` matrix.
  @differentiable(reverse, wrt: (self, input))
  func callAsFunction(_ input: Tensor<Float>, adjacency: Tensor<Float>) -> Tensor<Float> {
    matmul(withoutDerivative(at: adjacency), matmul(input, kernel))
  }
}

@Model
struct GCN {
  var gc1: GraphConv
  var gc2: GraphConv
  var dropout: Dropout

  /// Log probabilities of the classes of every node.
  @differentiable(reverse, wrt: self)
  func callAsFunction(_ features: Tensor<Float>, adjacency: Tensor<Float>, mode: Mode)
    -> Tensor<Float>
  {
    let hidden = dropout(gc1(features, adjacency: adjacency).relu(), mode: mode)
    return gc2(hidden, adjacency: adjacency).logSoftmax()
  }
}

struct Cora {
  /// `[nodes, words]`, each row summing to 1.
  var features: Tensor<Float>
  var labels: [Int32]
  var classes: Int
  /// `D^-1/2 (A + I) D^-1/2`, with the edges directed as in cora.cites.
  var adjacency: Tensor<Float>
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

  var matrix = [Float](repeating: 0, count: nodes * nodes)
  for i in 0..<nodes { matrix[i * nodes + i] = 1 }
  for edge in lines("cora.cites") {
    matrix[positions[Int(edge[0])!]! * nodes + positions[Int(edge[1])!]!] += 1
  }
  // Every row has its self loop, so no degree is zero.
  let scale: [Float] = (0..<nodes).map { i in
    (1 / matrix[i * nodes..<(i + 1) * nodes].reduce(0, +)).squareRoot()
  }
  for i in 0..<nodes {
    for j in 0..<nodes { matrix[i * nodes + j] *= scale[i] * scale[j] }
  }

  return Cora(
    features: Tensor(shape: [nodes, words], values: features), labels: labels, classes: names.count,
    adjacency: Tensor(shape: [nodes, nodes], values: matrix))
}

func run(epochs: Int) {
  let (learningRate, l2, dropoutRate, hiddenSize): (Float, Float, Float, Int) = (0.01, 5e-4, 0.5, 16)
  let printEvery = 20

  print("Loading dataset...")
  let cora = loadCora()
  var generator = SeededGenerator(seed: 42)
  var order = (0..<cora.labels.count).map { Int32($0) }
  order.shuffle(using: &generator)
  let testNodes = Array(order[..<1000])
  let validationNodes = Array(order[1000..<1500])
  let trainNodes = Array(order[1500...])

  func labels(_ nodes: [Int32]) -> Tensor<Int32> {
    Tensor(shape: [nodes.count], values: nodes.map { cora.labels[Int($0)] })
  }
  let trainLabels = labels(trainNodes)

  var model = GCN(
    gc1: GraphConv(inputs: cora.features.shape[1], outputs: hiddenSize, using: &generator),
    gc2: GraphConv(inputs: hiddenSize, outputs: cora.classes, using: &generator),
    dropout: Dropout(rate: dropoutRate, seed: 42))
  var optimizer = Adam(for: model, learningRate: learningRate)

  /// The mean loss and the accuracy on `nodes`.
  func test(_ nodes: [Int32]) -> (loss: Float, accuracy: Float) {
    let output = model(cora.features, adjacency: cora.adjacency, mode: .inference).rows(nodes)
    let targets = labels(nodes)
    let correct = zip(output.argmax(axis: 1).values, targets.values).filter { $0 == $1 }.count
    return (nllLoss(output, labels: targets).item(), Float(correct) / Float(nodes.count))
  }

  for epoch in stride(from: 1, through: epochs, by: 1) {
    let started = Date()
    var grads = gradient(at: model) { model in
      nllLoss(
        model(cora.features, adjacency: cora.adjacency, mode: .training).rows(trainNodes),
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
nonisolated(unsafe) let board = try Board("GCN")
nonisolated(unsafe) var globalStep = 0
let environment = ProcessInfo.processInfo.environment
let epochs = environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 200
// The GPU unless NABLA_DEVICE says otherwise.
let device =
  environment["NABLA_DEVICE"] == nil && Compute.isGPUAvailable ? Device.gpu : Compute.device
print("Using \(device.rawValue) device")
Compute.$device.withValue(device) { run(epochs: epochs) }
