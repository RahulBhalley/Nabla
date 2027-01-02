// github.com/pytorch/examples/time_sequence_prediction: two LSTM cells learn to predict the
// next value of shifted sine waves, trained with L-BFGS on the whole data set.
//
//   scripts/swiftw run NablaSineWaves -c release      # NABLA_STEPS, default 15
import ExampleSupport
import Foundation
import Nabla

useGPUByDefault()

@Model
struct Sequence {
  var lstm1: LSTMCell
  var lstm2: LSTMCell
  var linear: Dense

  /// `[batch, time]` to `[batch, time + future]`: the next value after every input, then
  /// `future` values predicted from the model's own output.
  @differentiable(reverse, wrt: self)
  func callAsFunction(_ input: Tensor<Float>, future: Int) -> Tensor<Float> {
    let batch = withoutDerivative(at: input.shape[0])
    var first = withoutDerivative(at: lstm1.zeroState(batch: batch))
    var second = withoutDerivative(at: lstm2.zeroState(batch: batch))
    var output = withoutDerivative(at: Tensor<Float>.zeros([batch, 1]))
    var outputs: [Tensor<Float>] = []
    let time = withoutDerivative(at: input.shape[1])
    for t in 0..<withoutDerivative(at: time + future) {
      let x = t < time ? withoutDerivative(at: input.slice(t..<t + 1, axis: 1)) : output
      first = lstm1(x, first)
      second = lstm2(first.slice(0..<51, axis: 1), second)
      output = linear(second.slice(0..<51, axis: 1), mode: .training)
      outputs += [output]
    }
    return Tensor.concatenated(outputs, axis: 1)
  }
}

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("SineWaves")
nonisolated(unsafe) var globalStep = 0
let steps = ProcessInfo.processInfo.environment["NABLA_STEPS"].flatMap { Int($0) } ?? 15
let output = try outputDirectory("sine-output")

// 100 sine waves of 1000 points with period 40 pi, each shifted by a random whole number.
var generator = SeededGenerator(seed: 2)
let waves: [[Float]] = (0..<100).map { _ in
  let shift = Int.random(in: -80..<80, using: &generator)
  return (0..<1000).map { Float(sin(Double($0 + shift) / 20)) }
}
func rows(_ range: Range<Int>, from: Int, to: Int) -> Tensor<Float> {
  Tensor(shape: [range.count, to - from], values: waves[range].flatMap { $0[from..<to] })
}
let input = rows(3..<100, from: 0, to: 999)
let target = rows(3..<100, from: 1, to: 1000)
let testInput = rows(0..<3, from: 0, to: 999)
let testTarget = rows(0..<3, from: 1, to: 1000)

var model = Sequence(
  lstm1: LSTMCell(inputs: 1, hidden: 51, using: &generator),
  lstm2: LSTMCell(inputs: 51, hidden: 51, using: &generator),
  linear: Dense(inputs: 51, outputs: 1, using: &generator))
var optimizer = LBFGS(for: model, learningRate: 0.8)
let clock = ContinuousClock()

print("device: \(Compute.device)")
var progress = ProgressBar("L-BFGS", total: steps)
for step in 0..<steps {
  let started = clock.now
  var losses: [Float] = []
  optimizer.step(&model) { model in
    let result = valueWithGradient(at: model) {
      meanSquaredError($0(input, future: 0), target)
    }
    losses.append(result.value)
    return result
  }
  let prediction = model(testInput, future: 1000)
  let testLoss = meanSquaredError(prediction.slice(0..<999, axis: 1), testTarget)
  progress.log(
    "step \(step): loss \(losses.first!) to \(losses.last!) in \(losses.count) evaluations, "
      + "test loss \(testLoss), \(clock.now - started)")
  progress.advance()
  board.scalar("loss/train", losses.last!, step: step)
  board.scalar("loss/test", testLoss, step: step)
  let values = prediction.values
  try savePlot(
    (0..<3).map { Array(values[$0 * 1999..<($0 + 1) * 1999]) }, known: 999,
    to: output.appending(path: "predict\(step).png"))
}
