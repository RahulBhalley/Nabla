// github.com/pytorch/examples/mnist_forward_forward: Hinton's Forward-Forward algorithm. The
// label is written into the first ten pixels, and each layer learns on its own to have a
// large "goodness" (mean square) for right labels and a small one for wrong labels.
//
//   scripts/swiftw run NablaForwardForward -c release      # NABLA_EPOCHS, default 1000
import ExampleSupport
import Foundation
import Nabla

useGPUByDefault()

/// Each row divided by its length: a layer sees only the direction of its input.
func direction(_ x: Tensor<Float>) -> Tensor<Float> {
  x / ((x * x).sum(axes: [1], keepDimensions: true).sqrt() + Tensor(1e-4))
}

/// `x` with its first ten pixels cleared, except the one at the row's label, which gets the
/// largest value in `x`.
func overlay(_ labels: [Int32], on x: Tensor<Float>) -> Tensor<Float> {
  var values = x.values
  let largest = values.max()!
  let (rows, width) = (x.shape[0], x.shape[1])
  for row in 0..<rows {
    for pixel in 0..<10 { values[row * width + pixel] = 0 }
    values[row * width + Int(labels[row])] = largest
  }
  return Tensor(shape: x.shape, values: values)
}

/// A dense ReLU layer with PyTorch's default weights for `nn.Linear`.
func linear(_ inputs: Int, _ outputs: Int, using g: inout SeededGenerator) -> Dense {
  var layer = Dense(inputs: inputs, outputs: outputs, activation: .relu, using: &g)
  let limit = 1 / Double(inputs).squareRoot()
  layer.weight = .randomUniform([inputs, outputs], low: -limit, high: limit, using: &g)
  layer.bias = .randomUniform([outputs], low: -limit, high: limit, using: &g)
  return layer
}

/// Trains one layer on the whole batch, and returns its outputs for the next layer.
func train(
  _ layer: inout Dense, positive: Tensor<Float>, negative: Tensor<Float>, epochs: Int,
  learningRate: Float, threshold: Float, logInterval: Int
) -> (positive: Tensor<Float>, negative: Tensor<Float>) {
  var optimizer = Adam(for: layer, learningRate: learningRate)
  let (right, wrong) = (direction(positive), direction(negative))
  let theta = Tensor<Float>(threshold)
  var progress = ProgressBar("layer", total: epochs)
  var losses: [Tensor<Float>] = []
  for epoch in 0..<epochs {
    let (loss, gradient) = lossAndGradient(at: layer) { layer -> Tensor<Float> in
      let a = layer(right)
      let b = layer(wrong)
      let goodRight = (a * a).mean(axes: [1])
      let goodWrong = (b * b).mean(axes: [1])
      // log(1 + exp(x)) is softplus.
      let margins = (theta - goodRight).concatenated(with: goodWrong - theta, axis: 0)
      return margins.softplus().mean()
    }
    optimizer.update(&layer, with: gradient)
    losses.append(loss)
    if epoch % logInterval == 0 { progress.log("Loss:  \(loss.item())") }
    progress.advance(String(format: "loss %.4f", losses[max(losses.count - 8, 0)].item()))
    globalStep += 1
    if globalStep % 10 == 0 { board.scalar("loss/train", loss.item(), step: globalStep) }
  }
  return (layer(right), layer(wrong))
}

/// The label whose overlay gives the most goodness, summed over the layers.
func predict(_ layers: [Dense], _ x: Tensor<Float>) -> [Int32] {
  let rows = x.shape[0]
  var goodness: [Tensor<Float>] = []
  for label in 0..<10 {
    var h = overlay([Int32](repeating: Int32(label), count: rows), on: x)
    var total = Tensor<Float>.zeros([rows])
    for layer in layers {
      h = layer(direction(h))
      total = total + (h * h).mean(axes: [1])
    }
    goodness.append(total.reshaped(to: [rows, 1]))
  }
  return Tensor<Float>.concatenated(goodness, axis: 1).argmax(axis: 1).values
}

func errorRate(_ predictions: [Int32], _ labels: [Int32]) -> Float {
  1 - Float(zip(predictions, labels).filter { $0 == $1 }.count) / Float(labels.count)
}

/// `size` random examples, normalized and flattened to `[size, 784]`.
func sample(_ set: LabeledDataset, _ size: Int, using g: inout SeededGenerator) -> (
  x: Tensor<Float>, y: [Int32]
) {
  var order = (0..<Int32(set.count)).map { $0 }
  order.shuffle(using: &g)
  let ids = Array(order.prefix(size))
  let labels = set.labels.values
  let images = set.inputs.rows(ids).reshaped(to: [ids.count, 784])
  return ((images - Tensor(0.1307)) * Tensor(1 / 0.3081), ids.map { labels[Int($0)] })
}

// MARK: - Training

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("ForwardForward")
nonisolated(unsafe) var globalStep = 0
let epochs = ProcessInfo.processInfo.environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 1000
let (learningRate, threshold, logInterval): (Float, Float, Int) = (0.03, 2, 10)
let (trainSize, testSize) = (50000, 10000)

var generator = SeededGenerator(seed: 1)
var layers = [linear(784, 500, using: &generator), linear(500, 500, using: &generator)]
let (x, y) = sample(loadMNIST("train"), trainSize, using: &generator)

// A wrong label for each image, chosen from the other nine.
let wrongLabels = y.map { label in
  let other = Int32.random(in: 0..<9, using: &generator)
  return other < label ? other : other + 1
}
var positive = overlay(y, on: x)
var negative = overlay(wrongLabels, on: x)
for i in layers.indices {
  print("training layer: ", i)
  (positive, negative) = train(
    &layers[i], positive: positive, negative: negative, epochs: epochs,
    learningRate: learningRate, threshold: threshold, logInterval: logInterval)
}
print("train error:", errorRate(predict(layers, x), y))
let (testX, testY) = sample(loadMNIST("t10k"), testSize, using: &generator)
print("test error:", errorRate(predict(layers, testX), testY))
