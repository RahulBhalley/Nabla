import Foundation
import Nabla

// A small convolutional network on MNIST.

@Model
struct ConvolutionalNet {
  var first: Conv2D
  var second: Conv2D
  var output: Dense

  @differentiable(reverse)
  func callAsFunction(_ images: Tensor<Float>) -> Tensor<Float> {
    let a = first(images, mode: .training).maxPool2d(size: 2)
    let b = second(a, mode: .training).maxPool2d(size: 2)
    let count = withoutDerivative(at: b.shape[0])
    return output(b.reshaped(to: [count, 7 * 7 * 16]), mode: .training)
  }
}

let directory = URL(
  filePath: ProcessInfo.processInfo.environment["NABLA_MNIST"]
    ?? NSHomeDirectory() + "/Library/Caches/Nabla/mnist")

func load(_ prefix: String) -> LabeledDataset {
  guard
    let pixels = try? Data(contentsOf: directory.appending(path: "\(prefix)-images-idx3-ubyte")),
    let digits = try? Data(contentsOf: directory.appending(path: "\(prefix)-labels-idx1-ubyte")),
    digits.count > 8, pixels.count == 16 + (digits.count - 8) * 784
  else {
    print("MNIST is missing from \(directory.path). Run scripts/fetch-mnist first.")
    exit(1)
  }
  let count = digits.count - 8
  return LabeledDataset(
    inputs: Tensor(shape: [count, 28, 28, 1], values: pixels.dropFirst(16).map { Float($0) / 255 }),
    labels: Tensor<Int32>(shape: [count], values: digits.dropFirst(8).map { Int32($0) }))
}

setlinebuf(stdout)
let train = load("train")
let test = load("t10k")
var generator = SeededGenerator(seed: 42)
var model = ConvolutionalNet(
  first: Conv2D(inputs: 1, outputs: 8, size: 3, padding: 1, activation: .relu, using: &generator),
  second: Conv2D(inputs: 8, outputs: 16, size: 3, padding: 1, activation: .relu, using: &generator),
  output: Dense(inputs: 7 * 7 * 16, outputs: 10, using: &generator))
var optimizer = Adam(for: model, learningRate: 0.002)
var loader = DataLoader(train, batchSize: 128, seed: 42)
var testLoader = DataLoader(test, batchSize: 500, shuffle: false)
let clock = ContinuousClock()

print("device: \(Compute.device.rawValue)")
for epoch in 1...3 {
  var total: Float = 0
  var batches = 0
  let elapsed = clock.measure {
    for (images, labels) in loader.epoch() {
      let (loss, gradient) = valueWithGradient(at: model) {
        softmaxCrossEntropy(logits: $0(images), labels: labels)
      }
      optimizer.update(&model, with: gradient)
      total += loss
      batches += 1
    }
  }
  var correct = 0
  for (images, labels) in testLoader.epoch() {
    correct += zip(model(images).argmax(axis: 1).values, labels.values).filter { $0 == $1 }.count
  }
  print(
    "epoch \(epoch): loss \(total / Float(batches)), test accuracy",
    "\(Double(correct) / Double(test.count) * 100)%, training took \(elapsed)")
}
