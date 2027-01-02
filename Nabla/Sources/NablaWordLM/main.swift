// github.com/pytorch/examples/word_language_model: an RNN or Transformer that predicts the next
// word of WikiText-2, trained with truncated backpropagation through time. Then it writes text.
//
//   scripts/swiftw run NablaWordLM -c release
//
// NABLA_MODEL is LSTM (default), GRU, RNN_TANH, RNN_RELU or Transformer. The other settings and
// their defaults are the original's: NABLA_EMSIZE 200, NABLA_NHID 200, NABLA_NLAYERS 2,
// NABLA_NHEAD 2, NABLA_LR 20, NABLA_CLIP 0.25, NABLA_EPOCHS 40, NABLA_BATCH_SIZE 20,
// NABLA_BPTT 35, NABLA_DROPOUT 0.2, NABLA_TIED 0, NABLA_SEED 1111, NABLA_LOG_INTERVAL 200,
// NABLA_USE_OPTIMIZER 0 (AdamW), NABLA_WORDS 1000, NABLA_TEMPERATURE 1.
// NABLA_STEPS limits the training batches per epoch. NABLA_DATA is the folder with train.txt,
// valid.txt and test.txt; NABLA_OUTPUT is where the weights and generated.txt go.
// Ctrl+C stops training early and goes on to the test set.
import Foundation
import ExampleSupport
import Nabla

useGPUByDefault()

// MARK: - Settings

func setting(_ name: String) -> String? { ProcessInfo.processInfo.environment["NABLA_" + name] }

func number<T: LosslessStringConvertible>(_ name: String, _ fallback: T) -> T {
  guard let text = setting(name) else { return fallback }
  guard let value = T(text) else { preconditionFailure("NABLA_\(name) is not a number: \(text)") }
  return value
}

func flag(_ name: String) -> Bool { ["1", "true", "yes"].contains(setting(name) ?? "") }

enum Kind: String, Sendable {
  case lstm = "LSTM"
  case gru = "GRU"
  case rnnTanh = "RNN_TANH"
  case rnnRelu = "RNN_RELU"
  case transformer = "Transformer"
}

enum Interrupt {
  nonisolated(unsafe) static var requested: sig_atomic_t = 0
}

// MARK: - Data

struct Corpus {
  var words: [String] = []
  var ids: [String: Int32] = [:]
  var train: [Int32] = []
  var valid: [Int32] = []
  var test: [Int32] = []

  init(folder: URL) throws {
    train = try tokenize(folder.appending(path: "train.txt"))
    valid = try tokenize(folder.appending(path: "valid.txt"))
    test = try tokenize(folder.appending(path: "test.txt"))
  }

  /// The ids of a file's words, with `<eos>` after every line. New words join the dictionary.
  private mutating func tokenize(_ url: URL) throws -> [Int32] {
    let text = try String(contentsOf: url, encoding: .utf8)
    var lines = text.unicodeScalars.split(separator: "\n", omittingEmptySubsequences: false)
    if lines.last?.isEmpty == true { lines.removeLast() }
    var result: [Int32] = []
    for line in lines {
      let pieces = line.split { scalar in
        if scalar.value == 32 { return true }
        if scalar.value < 128 { return scalar.value >= 9 && scalar.value <= 13 }
        return scalar.properties.isWhitespace
      }
      for piece in pieces { result.append(id(String(Substring(piece)))) }
      result.append(id("<eos>"))
    }
    return result
  }

  private mutating func id(_ word: String) -> Int32 {
    if let found = ids[word] { return found }
    let next = Int32(words.count)
    ids[word] = next
    words.append(word)
    return next
  }
}

/// The text cut into `batch` parallel streams of `rows` words each.
struct Streams {
  let values: [Int32]
  let batch: Int
  let rows: Int

  init(_ data: [Int32], batch: Int) {
    self.batch = batch
    rows = data.count / batch
    precondition(rows > 1, "the text is too short for \(batch) streams")
    values = Array(data[0..<rows * batch])
  }

  /// `[batch, time]` words from position `start`, and the word after each, in the same order.
  func window(at start: Int, length: Int) -> (inputs: Tensor<Int32>, targets: [Int32]) {
    let time = min(length, rows - 1 - start)
    var inputs: [Int32] = []
    var targets: [Int32] = []
    for stream in 0..<batch {
      let first = stream * rows + start
      inputs += values[first..<first + time]
      targets += values[first + 1..<first + 1 + time]
    }
    return (Tensor<Int32>(shape: [batch, time], values: inputs), targets)
  }
}

// MARK: - Model

/// Carries the recurrent state out of a differentiated call, cut off from its history.
final class StateBox {
  var state: Tensor<Float>
  init(_ state: Tensor<Float>) { self.state = state }
  func keep(_ next: Tensor<Float>) { state = next }
}

/// Sines and cosines of `[1, tokens, dimensions]`, added to the embeddings of a transformer.
func positions(_ tokens: Int, _ dimensions: Int) -> Tensor<Float> {
  var values = [Float](repeating: 0, count: tokens * dimensions)
  for position in 0..<tokens {
    for i in 0..<dimensions {
      let rate = Foundation.exp(Double(i / 2 * 2) * (-Foundation.log(10000.0) / Double(dimensions)))
      let angle = Double(position) * rate
      values[position * dimensions + i] = Float(i % 2 == 0 ? sin(angle) : cos(angle))
    }
  }
  return Tensor(shape: [1, tokens, dimensions], values: values)
}

/// An embedding, one of the recurrent stacks or a transformer encoder, and a decoder. Only the
/// array for the chosen kind holds a network; `outputWeight` is empty when the weights are tied.
@Model
struct LanguageModel {
  var table: Tensor<Float>
  var outputWeight: [Tensor<Float>]
  var outputBias: Tensor<Float>
  var lstm: [LSTM]
  var gru: [GRU]
  var rnn: [RNN]
  var encoder: [TransformerEncoder]
  @noDerivative let kind: Kind
  @noDerivative let drop: Dropout

  init(
    kind: Kind, vocabulary: Int, dimensions: Int, hidden: Int, layers: Int, heads: Int,
    dropout: Float, tied: Bool, using generator: inout SeededGenerator
  ) {
    let recurrent = kind != .transformer
    let width = recurrent ? hidden : dimensions
    let tie = tied && recurrent  // The original ignores --tied for the transformer.
    precondition(!tie || hidden == dimensions, "with tied weights, NHID must equal EMSIZE")
    table = .randomUniform([vocabulary, dimensions], low: -0.1, high: 0.1, using: &generator)
    outputWeight = []
    if !tie {
      outputWeight = [
        .randomUniform([width, vocabulary], low: -0.1, high: 0.1, using: &generator)
      ]
    }
    outputBias = .zeros([vocabulary])
    lstm = []
    gru = []
    rnn = []
    encoder = []
    switch kind {
    case .lstm:
      lstm = [
        LSTM(inputs: dimensions, hidden: hidden, layers: layers, dropout: dropout, using: &generator)
      ]
    case .gru:
      gru = [
        GRU(inputs: dimensions, hidden: hidden, layers: layers, dropout: dropout, using: &generator)
      ]
    case .rnnTanh, .rnnRelu:
      rnn = [
        RNN(
          inputs: dimensions, hidden: hidden, layers: layers, relu: kind == .rnnRelu,
          dropout: dropout, using: &generator)
      ]
    case .transformer:
      // The original leaves the layers' own dropout at PyTorch's 0.1.
      encoder = [
        TransformerEncoder(
          layers: layers, dimensions: dimensions, heads: heads, feedForward: hidden, dropout: 0.1,
          normalizesOutput: true, using: &generator)
      ]
    }
    self.kind = kind
    drop = Dropout(rate: dropout, seed: generator.next())
  }

  /// `[layers, batch, stateSize]` of zeros; unused by the transformer.
  func initialState(batch: Int) -> Tensor<Float> {
    switch kind {
    case .lstm: return lstm[0].zeroState(batch: batch)
    case .gru: return gru[0].zeroState(batch: batch)
    case .rnnTanh, .rnnRelu: return rnn[0].zeroState(batch: batch)
    case .transformer: return Tensor(0)
    }
  }

  /// `[batch, time, width]` for `[batch, time]` words. A recurrent model starts from `box`'s
  /// state and leaves its final state there. `causal` applies to the transformer only.
  @differentiable(reverse, wrt: self)
  func features(_ ids: Tensor<Int32>, box: StateBox, causal: Bool, mode: Mode) -> Tensor<Float> {
    let batch = withoutDerivative(at: ids.shape[0])
    let time = withoutDerivative(at: ids.shape[1])
    let dimensions = withoutDerivative(at: table.shape[1])
    let words = withoutDerivative(at: ids.values)
    let kind = withoutDerivative(at: self.kind)
    let drop = withoutDerivative(at: self.drop)
    let embedded = table.rows(words).reshaped(
      to: withoutDerivative(at: [batch, time, dimensions]))
    var value = embedded
    if kind == .transformer {
      let scale = withoutDerivative(at: Tensor<Float>(Float(dimensions).squareRoot()))
      let places = withoutDerivative(at: positions(time, dimensions))
      let input = drop(embedded * scale + places, mode: mode)
      let mask = withoutDerivative(at: causal ? causalMask(time) : nil)
      value = encoder[0](input, mask: mask, mode: mode)
    } else {
      let input = drop(embedded, mode: mode)
      let state = withoutDerivative(at: box.state)
      if kind == .lstm {
        let result = lstm[0].run(input, from: state, mode: mode)
        box.keep(withoutDerivative(at: result.state))
        value = drop(result.output, mode: mode)
      } else if kind == .gru {
        let result = gru[0].run(input, from: state, mode: mode)
        box.keep(withoutDerivative(at: result.state))
        value = drop(result.output, mode: mode)
      } else {
        let result = rnn[0].run(input, from: state, mode: mode)
        box.keep(withoutDerivative(at: result.state))
        value = drop(result.output, mode: mode)
      }
    }
    return value
  }

  /// `[rows, vocabulary]` logits for `[rows, width]` features.
  @differentiable(reverse)
  func decode(_ input: Tensor<Float>) -> Tensor<Float> {
    var weight = table
    if withoutDerivative(at: outputWeight.count) == 0 {
      weight = table.transposed()
    } else {
      weight = outputWeight[0]
    }
    return matmul(input, weight) + outputBias
  }

  /// The mean cross entropy of predicting `targets`, one per input word.
  @differentiable(reverse, wrt: self)
  func loss(_ ids: Tensor<Int32>, targets: [Int32], box: StateBox, mode: Mode) -> Tensor<Float> {
    let output = features(ids, box: box, causal: true, mode: mode)
    let width = withoutDerivative(at: output.shape[2])
    let flat = output.reshaped(to: withoutDerivative(at: [targets.count, width]))
    return meanCrossEntropy(decode(flat), targets)
  }
}

/// The place of each row's target in the row-major `[rows, classes]` logits.
func picks(_ targets: [Int32], classes: Int) -> [Int] {
  targets.enumerated().map { row, target in row * classes + Int(target) }
}

/// `nll_loss(log_softmax(logits), targets)`, holding far fewer `[rows, vocabulary]` tensors than
/// `crossEntropyLoss`, which builds its one-hot targets in main memory.
@differentiable(reverse, wrt: logits)
func meanCrossEntropy(_ logits: Tensor<Float>, _ targets: [Int32]) -> Tensor<Float> {
  let rows = withoutDerivative(at: logits.shape[0])
  let classes = withoutDerivative(at: logits.shape[1])
  // A constant shift does not change the result, and keeps exp from overflowing.
  let peak = withoutDerivative(at: logits.max(axis: 1).reshaped(to: [rows, 1]))
  let shifted = logits - peak
  let total = shifted.exp().sum(axes: [1])
  let places = withoutDerivative(at: picks(targets, classes: classes))
  let chosen = shifted.gathered(places, shape: withoutDerivative(at: [rows]))
  return (total.log() - chosen).mean()
}

/// `clip_grad_norm_`. The squares are summed where the gradient is, so that the millions of
/// values are not copied to main memory at every step, as `clipNorm(to:)` would.
func clip(_ gradient: inout LanguageModel.TangentVector, to limit: Float) {
  var squares = Tensor<Float>(0)
  let copy = gradient
  gradient.combine(copy) { value, _ in squares = squares + (value * value).sum() }
  // The factor stays a tensor, so nothing waits for the norm. It is 1 below the limit.
  let bound = Tensor<Float>(limit)
  let factor = bound / (squares.sqrt() + Tensor(1e-6)).maximum(bound)
  gradient.combine(copy) { value, _ in value = value * factor }
}

// MARK: - Program

/// A word drawn in proportion to `exp(logits / temperature)`.
func draw(_ logits: [Float], temperature: Double, using generator: inout SeededGenerator) -> Int {
  let scaled = logits.map { Double($0) / temperature }
  let peak = scaled.max()!
  let weights = scaled.map { Foundation.exp($0 - peak) }
  var left = Double.random(in: 0..<weights.reduce(0, +), using: &generator)
  for (index, weight) in weights.enumerated() {
    left -= weight
    if left < 0 { return index }
  }
  return weights.count - 1
}

func run() throws {
  let name = setting("MODEL") ?? "LSTM"
  guard let kind = Kind(rawValue: name) else {
    print("NABLA_MODEL must be LSTM, GRU, RNN_TANH, RNN_RELU or Transformer, not \(name)")
    exit(1)
  }
  let dimensions: Int = number("EMSIZE", 200)
  let hidden: Int = number("NHID", 200)
  let layers: Int = number("NLAYERS", 2)
  let heads: Int = number("NHEAD", 2)
  let clipLimit: Float = number("CLIP", 0.25)
  let epochs: Int = number("EPOCHS", 40)
  let batchSize: Int = number("BATCH_SIZE", 20)
  let bptt: Int = number("BPTT", 35)
  let dropout: Float = number("DROPOUT", 0.2)
  let seed: UInt64 = number("SEED", 1111)
  let logInterval: Int = number("LOG_INTERVAL", 200)
  let stepLimit: Int = number("STEPS", Int.max)
  let wordCount: Int = number("WORDS", 1000)
  let temperature: Double = number("TEMPERATURE", 1.0)
  var rate: Float = number("LR", 20)
  precondition(temperature >= 1e-3, "NABLA_TEMPERATURE has to be at least 0.001")
  precondition(epochs >= 0 && batchSize > 0 && bptt > 0 && logInterval > 0, "bad settings")

  let folder = URL(
    filePath: setting("DATA") ?? NSHomeDirectory() + "/Library/Caches/Nabla/wikitext-2")
  let corpus = try Corpus(folder: folder)
  let vocabulary = corpus.words.count
  let evaluationBatch = 10
  let train = Streams(corpus.train, batch: batchSize)
  let valid = Streams(corpus.valid, batch: evaluationBatch)
  let test = Streams(corpus.test, batch: evaluationBatch)

  let output = URL(filePath: setting("OUTPUT") ?? "wordlm-output")
  try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
  let weights = output.appending(path: "model.weights")

  var generator = SeededGenerator(seed: seed)
  var model = LanguageModel(
    kind: kind, vocabulary: vocabulary, dimensions: dimensions, hidden: hidden, layers: layers,
    heads: heads, dropout: dropout, tied: flag("TIED"), using: &generator)
  // As in the original, the optimizer keeps its first rate; only plain SGD is annealed.
  var optimizer: Adam<LanguageModel>? =
    flag("USE_OPTIMIZER") ? Adam(for: model, learningRate: rate, weightDecay: 0.01) : nil
  print("device: \(Compute.device), model: \(kind.rawValue), vocabulary: \(vocabulary)")

  func evaluate(_ data: Streams) -> Float {
    let box = StateBox(model.initialState(batch: data.batch))
    var total: Float = 0
    for start in stride(from: 0, to: data.rows - 1, by: bptt) {
      autoreleasepool {
        let (inputs, targets) = data.window(at: start, length: bptt)
        let loss = model.loss(inputs, targets: targets, box: box, mode: .inference)
        total += Float(inputs.shape[1]) * loss.item()
      }
    }
    return total / Float(data.rows - 1)
  }

  func trainEpoch(_ epoch: Int) {
    let box = StateBox(model.initialState(batch: batchSize))
    let batches = (train.rows - 1 + bptt - 1) / bptt
    var losses: [Tensor<Float>] = []
    var started = Date()
    var progress = ProgressBar("epoch \(epoch)", total: min(batches, stepLimit))
    for (batch, start) in stride(from: 0, to: train.rows - 1, by: bptt).enumerated() {
      if batch >= stepLimit || Interrupt.requested != 0 { break }
      autoreleasepool {
        let (inputs, targets) = train.window(at: start, length: bptt)
        var (loss, gradient) = lossAndGradient(at: model) {
          $0.loss(inputs, targets: targets, box: box, mode: .training)
        }
        clip(&gradient, to: clipLimit)
        if optimizer != nil {
          optimizer!.update(&model, with: gradient)
        } else {
          model.move(by: gradient.scaled(by: -rate))
        }
        losses.append(loss)
        progress.advance(String(format: "loss %.3f", losses[max(losses.count - 8, 0)].item()))
        globalStep += 1
        if globalStep % 10 == 0 { board.scalar("loss/train", loss.item(), step: globalStep) }
      }
      if batch % logInterval == 0 && batch > 0 {
        let mean = losses.reduce(0) { $0 + $1.item() } / Float(losses.count)
        let milliseconds = Date().timeIntervalSince(started) * 1000 / Double(losses.count)
        print(
          String(
            format: "| epoch %3d | %5d/%5d batches | lr %02.2f | ms/batch %5.2f | loss %5.2f | "
              + "ppl %8.2f", epoch, batch, batches, rate, milliseconds, mean,
            Foundation.exp(Double(mean))))
        losses = []
        started = Date()
      }
    }
    // A short run still shows its training loss.
    if stepLimit < batches && !losses.isEmpty {
      let mean = losses.reduce(0) { $0 + $1.item() } / Float(losses.count)
      print("epoch \(epoch): stopped at \(stepLimit) batches, training loss \(mean)")
    }
  }

  let rule = String(repeating: "-", count: 89)
  var best: Float?
  signal(SIGINT) { _ in
    Interrupt.requested = 1
    signal(SIGINT, SIG_DFL)  // A second Ctrl+C quits.
  }
  var epoch = 1
  while epoch <= epochs && Interrupt.requested == 0 {
    let started = Date()
    trainEpoch(epoch)
    if Interrupt.requested != 0 { break }
    let loss = evaluate(valid)
    print(rule)
    print(
      String(
        format: "| end of epoch %3d | time: %5.2fs | valid loss %5.2f | valid ppl %8.2f", epoch,
        Date().timeIntervalSince(started), loss, Foundation.exp(Double(loss))))
    print(rule)
    if best == nil || loss < best! {
      try model.saveWeights(to: weights)
      best = loss
    } else {
      rate /= 4
    }
    epoch += 1
  }
  if Interrupt.requested != 0 {
    print(rule)
    print("Exiting from training early")
  }
  signal(SIGINT, SIG_DFL)

  // The best saved model, if this run saved one.
  if best != nil { try model.loadWeights(from: weights) }
  let loss = evaluate(test)
  print(String(repeating: "=", count: 89))
  print(
    String(
      format: "| End of training | test loss %5.2f | test ppl %8.2f", loss,
      Foundation.exp(Double(loss))))
  print(String(repeating: "=", count: 89))

  // generate.py: words drawn one at a time, starting from a random one.
  var sampler = SeededGenerator(seed: seed)
  var context: [Int32] = [Int32(Int.random(in: 0..<vocabulary, using: &sampler))]
  let box = StateBox(model.initialState(batch: 1))
  var text = ""
  for i in 0..<wordCount {
    autoreleasepool {
      // The transformer reads everything so far, without a mask, as the original does.
      let inputs = Tensor<Int32>(shape: [1, context.count], values: context)
      let all = model.features(inputs, box: box, causal: false, mode: .inference)
      let time = all.shape[1]
      let last = all.slice(time - 1..<time, axis: 1).reshaped(to: [1, all.shape[2]])
      let word = draw(model.decode(last).values, temperature: temperature, using: &sampler)
      if kind == .transformer {
        context.append(Int32(word))
      } else {
        context = [Int32(word)]
      }
      text += corpus.words[word] + (i % 20 == 19 ? "\n" : " ")
    }
  }
  let generated = output.appending(path: "generated.txt")
  try text.write(to: generated, atomically: true, encoding: .utf8)
  print(text)
  print("wrote \(wordCount) words to \(generated.path)")
}

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("WordLM")
nonisolated(unsafe) var globalStep = 0
// Training is fastest with everything on the GPU; NABLA_DEVICE overrides that.
try Compute.$device.withValue(setting("DEVICE") == nil ? .gpu : Compute.device) { try run() }
