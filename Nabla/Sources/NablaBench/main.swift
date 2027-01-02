import Darwin
import Nabla

// `NablaBench llm` times a language model of SmolLM2-135M's size with random weights.
if CommandLine.arguments.contains("llm") {
  languageModelBenchmark()
  exit(0)
}

// Times matmul on sizes that matter for training. Best of several runs.
var generator = SeededGenerator(seed: 1)
let clock = ContinuousClock()
var sink: Float = 0

for (rows, inner, columns) in [(8, 8, 8), (128, 128, 128), (128, 784, 128), (512, 512, 512), (1024, 1024, 1024)] {
  let a = Tensor<Float>.randomUniform([rows, inner], using: &generator)
  let b = Tensor<Float>.randomUniform([inner, columns], using: &generator)
  var best = Duration.seconds(1000)
  for _ in 0..<(rows >= 1024 ? 3 : 10) {
    best = min(best, clock.measure { sink += matmul(a, b).values[0] })
  }
  let seconds = Double(best.components.seconds) + Double(best.components.attoseconds) / 1e18
  let billions = Double(2 * rows * inner * columns) / seconds / 1e9
  print("\(rows)x\(inner)x\(columns): \((seconds * 1e6).rounded() / 1000) ms, \((billions * 10).rounded() / 10) GFLOPS")
}
for size in [512, 1024] {
  let a = Tensor<Float16>.randomUniform([size, size], using: &generator)
  let b = Tensor<Float16>.randomUniform([size, size], using: &generator)
  var best = Duration.seconds(1000)
  for _ in 0..<3 { best = min(best, clock.measure { sink += Float(matmul(a, b).values[0]) }) }
  let milliseconds = Double(best.components.attoseconds) / 1e15 + Double(best.components.seconds) * 1e3
  print("Float16 \(size)x\(size)x\(size): \((milliseconds * 1000).rounded() / 1000) ms")
}
precondition(sink.isFinite)

// Elementwise operations, called from outside the library as a user would.
let x = Tensor<Float>.randomUniform([1_000_000], using: &generator)
let operations: [(String, () -> Tensor<Float>)] = [
  ("add", { x + x }), ("multiply", { x * x }), ("scale", { x * 2 }), ("relu", { x.relu() }),
  ("exp", { x.exp() }), ("sum", { x.sum() }),
]
for (name, operation) in operations {
  var best = Duration.seconds(1000)
  for _ in 0..<5 { best = min(best, clock.measure { sink += operation().values[0] }) }
  let milliseconds = Double(best.components.attoseconds) / 1e15 + Double(best.components.seconds) * 1e3
  print("\(name) of 1M: \((milliseconds * 100).rounded() / 100) ms")
}

// Whole training steps: forward, gradient and Adam, on made-up data.
for (hidden, batch) in [(128, 128), (2048, 512), (4096, 1024)] {
  var model = Sequential(
    Dense(inputs: 784, outputs: hidden, activation: .relu, using: &generator),
    Dense(inputs: hidden, outputs: 10, using: &generator))
  var optimizer = Adam(for: model)
  let images = Tensor<Float>.randomUniform([batch, 784], using: &generator)
  let labels = Tensor<Int32>(shape: [batch], values: (0..<batch).map { Int32($0 % 10) })
  func step() {
    let (loss, gradient) = valueWithGradient(at: model) {
      softmaxCrossEntropy(logits: $0(images, mode: .training), labels: labels)
    }
    optimizer.update(&model, with: gradient)
    sink += loss
  }
  step()  // warm up
  let elapsed = clock.measure {
    for _ in 0..<20 { step() }
    sink += model.first.weight.values[0]
    Compute.synchronize()
  }
  let milliseconds = (Double(elapsed.components.attoseconds) / 1e15 + Double(elapsed.components.seconds) * 1e3) / 20
  var usage = rusage()
  getrusage(RUSAGE_SELF, &usage)
  print("step hidden \(hidden) batch \(batch): \((milliseconds * 100).rounded() / 100) ms, peak \(usage.ru_maxrss / 1_048_576) MB")
}

/// 30 decoder layers, 576 wide, 9 heads sharing 3 key heads, 49152 tokens, all in Float16.
@MainActor func languageModelBenchmark() {
  var generator = SeededGenerator(seed: 1)
  let (layers, width, vocabulary) = (30, 576, 49_152)
  func weight(_ rows: Int, _ columns: Int) -> Tensor<Float16> {
    let tensor = Tensor<Float16>(
      shape: [rows, columns],
      values: (0..<rows * columns).map { _ in
        Float16.random(in: -0.04..<0.04, using: &generator)
      })
    tensor.keepOnGPU()
    return tensor
  }
  let blocks = (0..<layers).map { _ in
    DecoderBlock(
      attentionNorm: RMSNorm(dimensions: width),
      attention: GroupedQueryAttention(
        query: weight(width, 576), key: weight(width, 192), value: weight(width, 192),
        output: weight(576, width), heads: 9, keyHeads: 3),
      feedForwardNorm: RMSNorm(dimensions: width),
      feedForward: GatedFeedForward(
        gate: weight(width, 1536), up: weight(width, 1536), down: weight(1536, width)))
  }
  let table = weight(vocabulary, width)
  let head = weight(width, vocabulary)
  var caches = Array(repeating: KeyValueCache(), count: layers)
  var sampler = SeededGenerator(seed: 2)
  let choose = Sampler(temperature: 0.8, topK: 50, topP: 0.95)

  func next(_ ids: [Int32]) -> Int32 {
    var x = table.rows(ids).cast(to: Float.self).reshaped(to: [1, ids.count, width])
    for i in blocks.indices { x = blocks[i](x, cache: &caches[i]) }
    let last = x.slice(ids.count - 1..<ids.count, axis: 1)
    return choose(last.times(head), using: &sampler).values[0]
  }

  let clock = ContinuousClock()
  func seconds(_ d: Duration) -> Double {
    Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
  }
  _ = next([1])  // compile the kernels
  caches = Array(repeating: KeyValueCache(), count: layers)
  let prompt = (0..<128).map { Int32($0 * 37 % vocabulary) }
  var token: Int32 = 0
  let reading = clock.measure { token = next(prompt) }
  let writing = clock.measure { for _ in 0..<100 { token = next([token]) } }
  var usage = rusage()
  getrusage(RUSAGE_SELF, &usage)
  print("prompt of 128 tokens: \((seconds(reading) * 1000).rounded()) ms")
  print("100 new tokens: \((1000 / seconds(writing)).rounded() / 10) tokens per second")
  print("peak memory: \(usage.ru_maxrss / 1_048_576) MB")
}
