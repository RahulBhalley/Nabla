// github.com/pytorch/examples/language_translation: a Transformer that translates German to
// English, trained on Multi30k.
//
//   scripts/swiftw run NablaTranslation -c release      # NABLA_EPOCHS, default 30
//
// NABLA_STEPS stops each training epoch after that many batches, for a quick try.
// NABLA_SRC and NABLA_TGT choose the languages (default de and en). NABLA_MULTI30K is the
// folder holding the .gz files. After training it translates a few test sentences.
//
// `--inference`: set NABLA_MODEL to saved weights to translate lines typed on standard input.
//
// One difference from the example: it tokenizes with spaCy. Here a sentence is lowercased and
// split into words (runs of letters and digits) and single punctuation marks, so the
// vocabularies and losses are not comparable with the example's number for number.
import ExampleSupport
import Foundation
import Nabla

useGPUByDefault()

// MARK: - Data

/// The ids of the special tokens, which come first in every vocabulary.
enum Special {
  static let unknown: Int32 = 0
  static let padding: Int32 = 1
  static let beginning: Int32 = 2
  static let end: Int32 = 3
  static let tokens = ["<unk>", "<pad>", "<bos>", "<eos>"]
}

func tokenize(_ sentence: String) -> [String] {
  var tokens: [String] = []
  var word = ""
  for character in sentence.lowercased() {
    if character.isLetter || character.isNumber {
      word.append(character)
      continue
    }
    if !word.isEmpty {
      tokens.append(word)
      word = ""
    }
    if !character.isWhitespace { tokens.append(String(character)) }
  }
  if !word.isEmpty { tokens.append(word) }
  return tokens
}

/// Tokens in order of how often they occur, ties in alphabetical order, after the specials.
struct Vocabulary {
  let words: [String]
  private let ids: [String: Int32]

  init(_ sentences: [String]) {
    var counts: [String: Int] = [:]
    for sentence in sentences {
      for token in tokenize(sentence) { counts[token, default: 0] += 1 }
    }
    let sorted = counts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
    let words = Special.tokens + sorted.map(\.key)
    self.words = words
    ids = Dictionary(
      uniqueKeysWithValues: words.enumerated().map { ($0.element, Int32($0.offset)) })
  }

  var count: Int { words.count }

  /// The ids of a sentence between the beginning and end tokens.
  func encode(_ sentence: String) -> [Int32] {
    [Special.beginning] + tokenize(sentence).map { ids[$0] ?? Special.unknown } + [Special.end]
  }

  func decode(_ sentence: [Int32]) -> String {
    sentence.filter { $0 != Special.beginning && $0 != Special.end }.map { words[Int($0)] }
      .joined(separator: " ")
  }
}

/// The lines of a gzip file, read through `gunzip`.
func readLines(_ url: URL) throws -> [String] {
  guard FileManager.default.fileExists(atPath: url.path) else {
    print("\(url.path) is missing. Put Multi30k there, or set NABLA_MULTI30K.")
    exit(1)
  }
  let process = Process()
  let pipe = Pipe()
  process.executableURL = URL(filePath: "/usr/bin/gunzip")
  process.arguments = ["-c", url.path]
  process.standardOutput = pipe
  try process.run()
  // Read before waiting, or a full pipe would stop gunzip.
  let data = pipe.fileHandleForReading.readDataToEndOfFile()
  process.waitUntilExit()
  guard process.terminationStatus == 0 else {
    print("gunzip could not read \(url.path).")
    exit(1)
  }
  var lines = String(decoding: data, as: UTF8.self).components(separatedBy: "\n")
  if lines.last == "" { lines.removeLast() }
  return lines
}

/// One batch, padded at the end to its longest sentences.
struct Batch {
  let size: Int
  let sourceTokens: Int
  let targetTokens: Int
  /// `[size, sourceTokens]` and `[size, targetTokens]`.
  let source: Tensor<Int32>
  let target: Tensor<Int32>
  /// 1 where a token is padding.
  let sourcePadding: Tensor<Float>
  let targetPadding: Tensor<Float>
  /// The positions of `size * targetTokens` whose next token is not padding, and those tokens.
  let kept: [Int32]
  let labels: Tensor<Int32>

  init(_ pairs: ArraySlice<(source: [Int32], target: [Int32])>) {
    size = pairs.count
    let sourceTokens = pairs.map(\.source.count).max()!
    // The decoder reads all but the last token and predicts all but the first.
    let targetTokens = pairs.map(\.target.count).max()! - 1
    var source: [Int32] = []
    var target: [Int32] = []
    var kept: [Int32] = []
    var labels: [Int32] = []
    for pair in pairs {
      source += pair.source
      source += repeatElement(Special.padding, count: sourceTokens - pair.source.count)
      for position in 0..<targetTokens {
        let read = position < pair.target.count ? pair.target[position] : Special.padding
        if position + 1 < pair.target.count {
          kept.append(Int32(target.count))
          labels.append(pair.target[position + 1])
        }
        target.append(read)
      }
    }
    self.sourceTokens = sourceTokens
    self.targetTokens = targetTokens
    self.source = Tensor<Int32>(shape: [size, sourceTokens], values: source)
    self.target = Tensor<Int32>(shape: [size, targetTokens], values: target)
    sourcePadding = Tensor(
      shape: [size, sourceTokens], values: source.map { $0 == Special.padding ? 1 : 0 })
    targetPadding = Tensor(
      shape: [size, targetTokens], values: target.map { $0 == Special.padding ? 1 : 0 })
    self.kept = kept
    self.labels = Tensor<Int32>(shape: [labels.count], values: labels)
  }
}

/// Batches in file order: the example does not shuffle.
func batches(
  _ source: [String], _ target: [String], _ from: Vocabulary, _ to: Vocabulary, size: Int
) -> [Batch] {
  precondition(source.count == target.count, "the two languages have different line counts")
  let pairs = zip(source, target).map { (source: from.encode($0), target: to.encode($1)) }
  return stride(from: 0, to: pairs.count, by: size).map {
    Batch(pairs[$0..<min($0 + size, pairs.count)])
  }
}

// MARK: - Model

/// The sine and cosine position table, `[length, dimensions]`.
func positionTable(length: Int, dimensions: Int) -> Tensor<Float> {
  var values = [Float](repeating: 0, count: length * dimensions)
  for position in 0..<length {
    for i in stride(from: 0, to: dimensions, by: 2) {
      let angle = Double(position) * exp(-Double(i) * log(10000) / Double(dimensions))
      values[position * dimensions + i] = Float(sin(angle))
      values[position * dimensions + i + 1] = Float(cos(angle))
    }
  }
  return Tensor(shape: [length, dimensions], values: values)
}

/// A bias as `nn.Linear` draws it.
func linearBias(
  inputs: Int, outputs: Int, using g: inout SeededGenerator
) -> Tensor<Float> {
  let limit = 1 / Double(inputs).squareRoot()
  return .randomUniform([outputs], low: -limit, high: limit, using: &g)
}

/// The example draws every matrix Xavier uniform. `Dense` already does, except that PyTorch
/// keeps the query, key and value weights in one `[3 * dimensions, dimensions]` matrix,
/// whose limit is smaller by a factor of the square root of 2.
func matchInitialWeights(
  _ attention: inout MultiheadAttention
) {
  let factor = Float(0.5).squareRoot()
  attention.query.weight = attention.query.weight * factor
  attention.key.weight = attention.key.weight * factor
  attention.value.weight = attention.value.weight * factor
}

func matchInitialWeights(_ network: inout FeedForward, using g: inout SeededGenerator) {
  let (inputs, hidden) = (network.expand.weight.shape[0], network.expand.weight.shape[1])
  network.expand.bias = linearBias(inputs: inputs, outputs: hidden, using: &g)
  network.contract.bias = linearBias(inputs: hidden, outputs: inputs, using: &g)
}

@Model
struct Translator {
  var sourceEmbedding: Embedding
  var targetEmbedding: Embedding
  var transformer: Transformer
  var output: Dense
  @noDerivative let positions: Tensor<Float>
  @noDerivative let dropout: Dropout

  init(
    sourceVocabulary: Int, targetVocabulary: Int, layers: Int, dimensions: Int, heads: Int,
    feedForward: Int, dropout rate: Float, using g: inout SeededGenerator
  ) {
    sourceEmbedding = Embedding(
      vocabulary: sourceVocabulary, dimensions: dimensions, using: &g)
    targetEmbedding = Embedding(
      vocabulary: targetVocabulary, dimensions: dimensions, using: &g)
    let sourceLimit = (6 / Double(sourceVocabulary + dimensions)).squareRoot()
    sourceEmbedding.table = .randomUniform(
      [sourceVocabulary, dimensions], low: -sourceLimit, high: sourceLimit, using: &g)
    let targetLimit = (6 / Double(targetVocabulary + dimensions)).squareRoot()
    targetEmbedding.table = .randomUniform(
      [targetVocabulary, dimensions], low: -targetLimit, high: targetLimit, using: &g)

    var transformer = Transformer(
      dimensions: dimensions, heads: heads, encoderLayers: layers, decoderLayers: layers,
      feedForward: feedForward, dropout: rate, using: &g)
    for i in 0..<layers {
      matchInitialWeights(&transformer.encoder.layers[i].attention)
      matchInitialWeights(&transformer.encoder.layers[i].feedForward, using: &g)
      matchInitialWeights(&transformer.decoder.layers[i].attention)
      matchInitialWeights(&transformer.decoder.layers[i].memoryAttention)
      matchInitialWeights(&transformer.decoder.layers[i].feedForward, using: &g)
    }
    self.transformer = transformer
    output = Dense(inputs: dimensions, outputs: targetVocabulary, using: &g)
    output.bias = linearBias(inputs: dimensions, outputs: targetVocabulary, using: &g)
    positions = positionTable(length: 5000, dimensions: dimensions)
    dropout = Dropout(rate: rate, seed: g.next())
  }

  /// Mean cross entropy over the target tokens that are not padding.
  @differentiable(reverse, wrt: self)
  func loss(_ batch: Batch, mode: Mode) -> Tensor<Float> {
    let sourcePositions = withoutDerivative(at: positions.slice(0..<batch.sourceTokens))
    let targetPositions = withoutDerivative(at: positions.slice(0..<batch.targetTokens))
    let source = dropout(sourceEmbedding(batch.source) + sourcePositions, mode: mode)
    let target = dropout(targetEmbedding(batch.target) + targetPositions, mode: mode)
    let mask = withoutDerivative(at: causalMask(batch.targetTokens))
    let decoded = transformer(
      source, target, sourceMask: nil, targetMask: mask, sourcePadding: batch.sourcePadding,
      targetPadding: batch.targetPadding, mode: mode)
    let shape = withoutDerivative(at: decoded.shape)
    // Only the positions that count go to the large output layer. The loss is the same as
    // ignoring padding afterwards, and takes much less memory.
    let flat = decoded.reshaped(to: withoutDerivative(at: [shape[0] * shape[1], shape[2]]))
    let logits = output(flat.rows(batch.kept), mode: mode)
    return crossEntropyLoss(logits, labels: batch.labels)
  }

  /// Greedy decoding of one encoded sentence, at most `source.count + 5` tokens long.
  func translate(_ source: [Int32]) -> [Int32] {
    let ids = Tensor<Int32>(shape: [1, source.count], values: source)
    let memory = transformer.encoder(
      sourceEmbedding(ids) + positions.slice(0..<source.count))
    var result = [Special.beginning]
    for _ in 0..<source.count + 4 {
      let length = result.count
      let so = Tensor<Int32>(shape: [1, length], values: result)
      let decoded = transformer.decoder(
        targetEmbedding(so) + positions.slice(0..<length), memory: memory,
        mask: causalMask(length))
      let last = decoded.reshaped(to: [length, decoded.shape[2]]).slice(length - 1..<length)
      let next = output(last).argmax(axis: 1).values[0]
      result.append(next)
      if next == Special.end { break }
    }
    return result
  }
}

// MARK: - Training

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("Translation")
nonisolated(unsafe) var globalStep = 0
let environment = ProcessInfo.processInfo.environment
let epochs = environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 30
let stepLimit = environment["NABLA_STEPS"].flatMap { Int($0) } ?? .max
let sourceLanguage = environment["NABLA_SRC"] ?? "de"
let targetLanguage = environment["NABLA_TGT"] ?? "en"
let batchSize = 128
let folder = URL(
  filePath: environment["NABLA_MULTI30K"] ?? NSHomeDirectory() + "/Library/Caches/Nabla/multi30k")
let directory = try outputDirectory("translation-output")

func readSplit(_ split: String, _ language: String) throws -> [String] {
  try readLines(folder.appending(path: "\(split).\(language).gz"))
}

print("Translation task: \(sourceLanguage) -> \(targetLanguage)")
let trainSource = try readSplit("train", sourceLanguage)
let trainTarget = try readSplit("train", targetLanguage)
let sourceVocabulary = Vocabulary(trainSource)
let targetVocabulary = Vocabulary(trainTarget)
print("\(sourceLanguage) vocab size: \(sourceVocabulary.count)")
print("\(targetLanguage) vocab size: \(targetVocabulary.count)")

var generator = SeededGenerator(seed: 1)
var model = Translator(
  sourceVocabulary: sourceVocabulary.count, targetVocabulary: targetVocabulary.count, layers: 5,
  dimensions: 512, heads: 8, feedForward: 512, dropout: 0.1, using: &generator)

if CommandLine.arguments.contains("--inference") {
  guard let weights = environment["NABLA_MODEL"] else {
    print("Set NABLA_MODEL to saved weights.")
    exit(1)
  }
  try model.loadWeights(from: URL(filePath: weights))
  print("> ", terminator: "")
  fflush(stdout)
  while let sentence = readLine() {
    print(targetVocabulary.decode(model.translate(sourceVocabulary.encode(sentence))))
    print("> ", terminator: "")
    fflush(stdout)
  }
  exit(0)
}

let training = batches(
  trainSource, trainTarget, sourceVocabulary, targetVocabulary, size: batchSize)
let validation = batches(
  try readSplit("val", sourceLanguage), try readSplit("val", targetLanguage), sourceVocabulary,
  targetVocabulary, size: batchSize)

var optimizer = Adam(
  for: model, learningRate: 1e-4, beta1: 0.9, beta2: 0.98, epsilon: 1e-9)
let steps = min(training.count, stepLimit)
let clock = ContinuousClock()
var best = Float.infinity

print("device: \(Compute.device)")
for epoch in 1...epochs {
  let started = clock.now
  var losses: [Tensor<Float>] = []
  var progress = ProgressBar("epoch \(epoch)/\(epochs)", total: steps)
  for step in 0..<steps {
    let batch = training[step]
    let (loss, gradient) = lossAndGradient(at: model) { $0.loss(batch, mode: .training) }
    optimizer.update(&model, with: gradient)
    losses.append(loss)
    progress.advance(String(format: "loss %.4f", losses[max(losses.count - 8, 0)].item()))
    globalStep += 1
    if globalStep % 10 == 0 {
      board.scalar("loss/train", loss.item(), step: globalStep)
    }
    if step % 10 == 0 {
      progress.log("epoch \(epoch), batch \(step + 1)/\(training.count): loss \(loss.item())")
    }
  }
  let trainingTime = clock.now - started

  var validationLoss: Float = 0
  for batch in validation { validationLoss += model.loss(batch, mode: .inference).item() }
  validationLoss /= Float(validation.count)

  if validationLoss < best {
    best = validationLoss
    print("New best model, saving...")
    try model.saveWeights(to: directory.appending(path: "best.weights"))
  }
  try model.saveWeights(to: directory.appending(path: "last.weights"))
  print(
    String(
      format: "Epoch: %d\n\tTrain loss: %.3f\n\tVal loss: %.3f", epoch,
      losses.reduce(0) { $0 + $1.item() } / Float(steps), validationLoss))
  print("\tEpoch time = \(trainingTime)")
}

let testSource = try readSplit("test_2016_flickr", sourceLanguage)
let testTarget = try readSplit("test_2016_flickr", targetLanguage)
for (sentence, reference) in zip(testSource, testTarget).prefix(5) {
  print("\nsource:     \(sentence)")
  print("reference:  \(reference)")
  print(
    "translated: "
      + targetVocabulary.decode(model.translate(sourceVocabulary.encode(sentence))))
}
