import Foundation
import Nabla

@Model
struct Classifier: Layer {
  var hidden: Dense
  var output: Dense

  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    output(hidden(input, mode: mode), mode: mode)
  }
}

struct Split {
  let images: Tensor<Float>
  let labels: Tensor<Int32>

  var count: Int { labels.count }

  /// Reads a pair of IDX files, with pixels scaled to 0...1.
  init(directory: URL, prefix: String) throws {
    let pixels = try Data(contentsOf: directory.appending(path: "\(prefix)-images-idx3-ubyte"))
    let digits = try Data(contentsOf: directory.appending(path: "\(prefix)-labels-idx1-ubyte"))
    let count = digits.count - 8
    precondition(count > 0 && pixels.count == 16 + count * 784, "\(prefix) files are damaged")
    images = Tensor(shape: [count, 784], values: pixels.dropFirst(16).map { Float($0) / 255 })
    labels = Tensor<Int32>(shape: [count], values: digits.dropFirst(8).map { Int32($0) })
  }
}

let environment = ProcessInfo.processInfo.environment
let directory = URL(
  filePath: environment["NABLA_MNIST"] ?? NSHomeDirectory() + "/Library/Caches/Nabla/mnist")
let train: Split
let test: Split
do {
  train = try Split(directory: directory, prefix: "train")
  test = try Split(directory: directory, prefix: "t10k")
} catch {
  print("MNIST is missing from \(directory.path). Run scripts/fetch-mnist first.")
  exit(1)
}

var generator = SeededGenerator(seed: 42)
var model = Classifier(
  hidden: Dense(inputs: 784, outputs: 128, activation: .relu, using: &generator),
  output: Dense(inputs: 128, outputs: 10, using: &generator))
var optimizer = Adam(for: model, learningRate: 0.001)

let batchSize = 128
let clock = ContinuousClock()
var order = (0..<Int32(train.count)).map { $0 }

for epoch in 1...5 {
  order.shuffle(using: &generator)
  var total: Float = 0
  var batches = 0
  let elapsed = clock.measure {
    for start in stride(from: 0, to: order.count, by: batchSize) {
      let ids = Array(order[start..<min(start + batchSize, order.count)])
      let images = train.images.rows(ids)
      let labels = Tensor<Int32>(shape: [ids.count], values: ids.map { train.labels.values[Int($0)] })
      let (loss, gradient) = valueWithGradient(at: model) {
        softmaxCrossEntropy(logits: $0(images, mode: .training), labels: labels)
      }
      optimizer.update(&model, with: gradient)
      total += loss
      batches += 1
    }
  }
  let predictions = model(test.images).argmax(axis: 1)
  let correct = zip(predictions.values, test.labels.values).filter { $0 == $1 }.count
  print(
    "epoch \(epoch): loss \(total / Float(batches)), test accuracy",
    "\(Double(correct) / Double(test.count) * 100)%, training took \(elapsed)")
}
