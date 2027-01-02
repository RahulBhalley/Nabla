// github.com/pytorch/examples/mnist: two convolutions and two dense layers with dropout,
// trained with Adadelta, the learning rate multiplied by 0.7 after each epoch.
//
//   scripts/swiftw run NablaTorchMNIST -c release      # NABLA_EPOCHS, default 14
import ExampleSupport
import Foundation
import Nabla

@Model
struct Net: Layer {
  var conv1: Conv2D
  var conv2: Conv2D
  var drop1: Dropout
  var drop2: Dropout
  var fc1: Dense
  var fc2: Dense

  @differentiable(reverse)
  func callAsFunction(_ images: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let a = conv1(images, mode: mode).relu()
    let b = conv2(a, mode: mode).relu().maxPool2d(size: 2)
    let count = withoutDerivative(at: b.shape[0])
    let flat = drop1(b, mode: mode).reshaped(to: [count, 12 * 12 * 64])
    let hidden = drop2(fc1(flat, mode: mode).relu(), mode: mode)
    return fc2(hidden, mode: mode).logSoftmax()
  }
}

setlinebuf(stdout)
let epochs = ProcessInfo.processInfo.environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 14
func normalized(_ set: LabeledDataset) -> LabeledDataset {
  LabeledDataset(
    inputs: (set.inputs - Tensor(0.1307)) * Tensor(1 / 0.3081), labels: set.labels)
}
let train = normalized(loadMNIST("train"))
let test = normalized(loadMNIST("t10k"))

var generator = SeededGenerator(seed: 1)
var model = Net(
  conv1: Conv2D(inputs: 1, outputs: 32, size: 3, using: &generator),
  conv2: Conv2D(inputs: 32, outputs: 64, size: 3, using: &generator),
  drop1: Dropout(rate: 0.25, seed: 2), drop2: Dropout(rate: 0.5, seed: 3),
  fc1: Dense(inputs: 9216, outputs: 128, using: &generator),
  fc2: Dense(inputs: 128, outputs: 10, using: &generator))
var optimizer = Adadelta(for: model, learningRate: 1)
var loader = DataLoader(train, batchSize: 64, seed: 1)
var testLoader = DataLoader(test, batchSize: 1000, shuffle: false)
let clock = ContinuousClock()

print("device: \(Compute.device)")
for epoch in 1...epochs {
  let started = clock.now
  var total: Float = 0
  var batches = 0
  for (images, labels) in loader.epoch() {
    let (loss, gradient) = valueWithGradient(at: model) {
      nllLoss($0(images, mode: .training), labels: labels).item()
    }
    optimizer.update(&model, with: gradient)
    total += loss
    batches += 1
  }
  var testLoss: Float = 0
  var correct = 0
  for (images, labels) in testLoader.epoch() {
    let output = model(images)
    testLoss += nllLoss(output, labels: labels, reduction: .sum).item()
    correct += zip(output.argmax(axis: 1).values, labels.values).filter { $0 == $1 }.count
  }
  print(
    "epoch \(epoch): train loss \(total / Float(batches)), test loss",
    "\(testLoss / Float(test.count)), accuracy \(correct)/\(test.count), \(clock.now - started)")
  optimizer.learningRate *= 0.7
}
