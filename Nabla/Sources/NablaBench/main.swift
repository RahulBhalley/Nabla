import Nabla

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
