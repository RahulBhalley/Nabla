// github.com/pytorch/examples/mnist_rnn: an LSTM reads each digit row by row, trained with
// Adadelta, the learning rate multiplied by 0.7 after each epoch.
//
//   scripts/swiftw run NablaMNISTRNN -c release      # NABLA_EPOCHS, default 14
import ExampleSupport
import Foundation
import Nabla

useGPUByDefault()

@Model
struct Net: Layer {
  var rnn: LSTM
  var batchnorm: BatchNorm
  var drop1: Dropout
  var drop2: Dropout
  var fc1: Dense
  var fc2: Dense

  /// `[batch, 28, 28]` to log probabilities of the ten digits.
  @differentiable(reverse)
  func callAsFunction(_ images: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let batch = withoutDerivative(at: images.shape[0])
    let last = rnn(images, mode: mode).slice(27..<28, axis: 1).reshaped(to: [batch, 64])
    let a = drop1(batchnorm(last, mode: mode), mode: mode)
    let b = drop2(fc1(a, mode: mode).relu(), mode: mode)
    return fc2(b, mode: mode).logSoftmax()
  }
}

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("MNISTRNN")
nonisolated(unsafe) var globalStep = 0
let epochs = ProcessInfo.processInfo.environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 14
func prepared(_ set: LabeledDataset) -> LabeledDataset {
  LabeledDataset(
    inputs: ((set.inputs - Tensor(0.1307)) * Tensor(1 / 0.3081))
      .reshaped(to: [set.count, 28, 28]),
    labels: set.labels)
}
let train = prepared(loadMNIST("train"))
let test = prepared(loadMNIST("t10k"))

var generator = SeededGenerator(seed: 1)
var model = Net(
  rnn: LSTM(inputs: 28, hidden: 64, using: &generator),
  batchnorm: BatchNorm(channels: 64),
  drop1: Dropout(rate: 0.25, seed: 2), drop2: Dropout(rate: 0.5, seed: 3),
  fc1: Dense(inputs: 64, outputs: 32, using: &generator),
  fc2: Dense(inputs: 32, outputs: 10, using: &generator))
var optimizer = Adadelta(for: model, learningRate: 1)
var loader = DataLoader(train, batchSize: 64, seed: 1)
var testLoader = DataLoader(test, batchSize: 1000, shuffle: false)
let clock = ContinuousClock()

print("device: \(Compute.device)")
for epoch in 1...epochs {
  let started = clock.now
  var losses: [Tensor<Float>] = []
  var progress = ProgressBar(
    "epoch \(epoch)/\(epochs)", total: (train.count + 63) / 64)
  for (images, labels) in loader.epoch() {
    let (loss, gradient) = lossAndGradient(at: model) {
      nllLoss($0(images, mode: .training), labels: labels)
    }
    optimizer.update(&model, with: gradient)
    losses.append(loss)
    // A loss a few steps old is ready, so showing it does not wait.
    progress.advance(String(format: "loss %.4f", losses[max(losses.count - 8, 0)].item()))
    globalStep += 1
    if globalStep % 10 == 0 {
      board.scalar("loss/train", loss.item(), step: globalStep)
    }
  }
  // Every batch is queued before any result is read, so that the GPU never waits.
  let results = testLoader.epoch().map { images, labels in
    let output = model(images)
    return (output, nllLoss(output, labels: labels, reduction: .sum), labels)
  }
  var testLoss: Float = 0
  var correct = 0
  for (output, loss, labels) in Array(results) {
    testLoss += loss.item()
    correct += zip(output.argmax(axis: 1).values, labels.values).filter { $0 == $1 }.count
  }
  board.scalar("loss/test", testLoss / Float(test.count), step: epoch)
  board.scalar("accuracy/test", Float(correct) / Float(test.count), step: epoch)
  board.histogram("fc1/weight", model.fc1.weight, step: epoch)
  print(
    "epoch \(epoch): train loss \(losses.reduce(0) { $0 + $1.item() } / Float(losses.count)), test loss",
    "\(testLoss / Float(test.count)), accuracy \(correct)/\(test.count), \(clock.now - started)")
  optimizer.learningRate *= 0.7
}
