import Foundation
import Nabla

// A small character level transformer, trained on the text of this repository's docs.

let context = 64
let dimensions = 64
let batchSize = 32
let steps = Int(ProcessInfo.processInfo.environment["NABLA_STEPS"] ?? "") ?? 3000

@Model
struct CharacterModel {
  var tokens: Embedding
  var positions: Tensor<Float>
  var blocks: [TransformerBlock]
  var finalNorm: LayerNorm
  var head: Dense
  @noDerivative var vocabulary: Int

  /// `ids` is `[batch, length]`; the result is `[batch * length, vocabulary]`.
  @differentiable(reverse)
  func callAsFunction(_ ids: Tensor<Int32>) -> Tensor<Float> {
    let shape = withoutDerivative(at: ids.shape)
    var x = tokens(ids) + positions.slice(0..<shape[1])
    for i in 0..<withoutDerivative(at: blocks.count) { x = blocks[i](x, mode: .training) }
    let flat = finalNorm(x, mode: .training).reshaped(to: [shape[0] * shape[1], dimensions])
    return head(flat, mode: .training)
  }
}

/// A function rather than top level code, so that nothing is global mutable state.
func run() throws {
  setlinebuf(stdout)  // show progress as it happens, even through a pipe
  let documents = URL(filePath: #filePath).deletingLastPathComponent()
    .appending(path: "../../../docs").standardized
  let names = (try? FileManager.default.contentsOfDirectory(atPath: documents.path)) ?? []
  var text: [UInt8] = []
  for name in names.sorted() where name.hasSuffix(".md") || name.hasSuffix(".rst") {
    let bytes = (try? Data(contentsOf: documents.appending(path: name))) ?? Data()
    text += bytes.filter { $0 == 10 || (32..<127).contains($0) }
  }
  guard text.count > 100_000 else {
    print("no training text found in \(documents.path)")
    exit(1)
  }

  let characters = Array(Set(text)).sorted()
  var ids = [Int32](repeating: 0, count: 256)
  for (id, character) in characters.enumerated() { ids[Int(character)] = Int32(id) }
  let encoded = text.map { ids[Int($0)] }
  let split = encoded.count * 9 / 10
  print("\(text.count) characters of documentation, \(characters.count) distinct")

  var generator = SeededGenerator(seed: 1)
  func batch(from range: Range<Int>) -> (inputs: Tensor<Int32>, targets: Tensor<Int32>) {
    var inputs: [Int32] = []
    var targets: [Int32] = []
    for _ in 0..<batchSize {
      let start = Int.random(in: range.lowerBound..<(range.upperBound - context - 1), using: &generator)
      inputs += encoded[start..<start + context]
      targets += encoded[start + 1..<start + context + 1]
    }
    return (
      Tensor(shape: [batchSize, context], values: inputs),
      Tensor(shape: [batchSize * context], values: targets))
  }

  func makeModel(using generator: inout SeededGenerator) -> CharacterModel {
    CharacterModel(
      tokens: Embedding(vocabulary: characters.count, dimensions: dimensions, using: &generator),
      positions: .randomNormal([context, dimensions], standardDeviation: 0.02, using: &generator),
      blocks: (0..<2).map { _ in
        TransformerBlock(dimensions: dimensions, heads: 4, causal: true, using: &generator)
      },
      finalNorm: LayerNorm(dimensions: dimensions),
      head: Dense(inputs: dimensions, outputs: characters.count, using: &generator),
      vocabulary: characters.count)
  }

  /// Writes `length` characters after `prompt`, sampling from the model.
  func sample(_ model: CharacterModel, prompt: String, length: Int, temperature: Float) -> String {
    var written = prompt.utf8.map { ids[Int($0)] }
    var random = SeededGenerator(seed: 5)
    for _ in 0..<length {
      let window = Array(written.suffix(context))
      let logits = model(Tensor(shape: [1, window.count], values: window))
      let last = logits.slice(window.count - 1..<window.count)
      let probabilities = (last / temperature).softmax().values
      var remaining = Float.random(in: 0..<1, using: &random)
      var chosen = probabilities.count - 1
      for (id, probability) in probabilities.enumerated() {
        remaining -= probability
        if remaining < 0 {
          chosen = id
          break
        }
      }
      written.append(Int32(chosen))
    }
    return String(decoding: written.map { characters[Int($0)] }, as: UTF8.self)
  }

  var model = makeModel(using: &generator)
  var optimizer = Adam(for: model, learningRate: 0.003, weightDecay: 0.01)
  let held = (0..<5).map { _ in batch(from: split..<encoded.count) }
  func heldOutLoss() -> Float {
    held.reduce(0) { $0 + softmaxCrossEntropy(logits: model($1.inputs), labels: $1.targets) }
      / Float(held.count)
  }

  print("device: \(Compute.device.rawValue), untrained held-out loss \(heldOutLoss())")
  let clock = ContinuousClock()
  var started = clock.now
  var total: Float = 0
  for step in 1...steps {
    let (inputs, targets) = batch(from: 0..<split)
    let (loss, gradient) = valueWithGradient(at: model) {
      softmaxCrossEntropy(logits: $0(inputs), labels: targets)
    }
    optimizer.update(&model, with: gradient)
    total += loss
    if step % 500 == 0 || step == steps {
      let count = Float((step - 1) % 500 + 1)
      print("step \(step): loss \(total / count), held-out \(heldOutLoss()), \(started.duration(to: clock.now))")
      total = 0
      started = clock.now
    }
  }

  let weights = URL(filePath: NSHomeDirectory() + "/Library/Caches/Nabla")
  try FileManager.default.createDirectory(at: weights, withIntermediateDirectories: true)
  let file = weights.appending(path: "character-model.weights")
  try model.saveWeights(to: file)
  var reloaded = makeModel(using: &generator)
  try reloaded.loadWeights(from: file)
  let probe = held[0].inputs
  print("saved weights, reloaded, outputs identical: \(reloaded(probe) == model(probe))")

  print("--- sample ---")
  print(sample(reloaded, prompt: "The compiler ", length: 400, temperature: 0.6))
}

try run()
