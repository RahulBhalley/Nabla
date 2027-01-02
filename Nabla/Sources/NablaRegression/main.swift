// github.com/pytorch/examples/regression: fits a random polynomial of degree 4 with one linear
// layer, smooth L1 loss and plain gradient descent, until the loss of a batch is below 0.001.
//
//   scripts/swiftw run NablaRegression -c release
//
// The original is not seeded; this one is, so that runs can be repeated.
import Foundation
import ExampleSupport
import Nabla

let polynomialDegree = 4

/// A matrix with columns [x, x^2, x^3, x^4] for `x` of shape `[batch, 1]`.
func makeFeatures(_ x: Tensor<Float>, degree: Int) -> Tensor<Float> {
  var powers = [x]
  for _ in 1..<degree { powers.append(powers[powers.count - 1] * x) }
  return Tensor.concatenated(powers, axis: 1)
}

func polynomialDescription(_ weights: [Float], _ bias: Float) -> String {
  var result = "y = "
  for (i, w) in weights.enumerated() {
    result += String(format: "%+.2f x^%d ", Double(w), Int32(i + 1))
  }
  return result + String(format: "%+.2f", Double(bias))
}

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("Regression")
nonisolated(unsafe) var globalStep = 0
var generator = SeededGenerator(seed: 1)
let targetWeights = Tensor<Float>.randomNormal([polynomialDegree, 1], using: &generator) * 5
let targetBias = Tensor<Float>.randomNormal([1], using: &generator) * 5

// torch.nn.Linear starts weights and bias uniform in +-1/sqrt(inputs).
var model = Dense(inputs: polynomialDegree, outputs: 1, using: &generator)
let limit = 1 / Double(polynomialDegree).squareRoot()
model.weight = .randomUniform([polynomialDegree, 1], low: -limit, high: limit, using: &generator)
model.bias = .randomUniform([1], low: -limit, high: limit, using: &generator)
var optimizer = SGD(for: model, learningRate: 0.1)

var batches = 0
var loss: Float = 0
repeat {
  batches += 1
  let random = Tensor<Float>.randomNormal([32, 1], using: &generator)
  let x = makeFeatures(random, degree: polynomialDegree)
  let y = matmul(x, targetWeights) + targetBias
  let (value, gradient) = valueWithGradient(at: model) {
    smoothL1Loss($0(x, mode: .training), y).item()
  }
  optimizer.update(&model, with: gradient)
  loss = value
  board.scalar("loss/train", value, step: batches)
} while !(loss < 1e-3)

print("Loss: \(String(format: "%.6f", Double(loss))) after \(batches) batches")
print("==> Learned function:\t" + polynomialDescription(model.weight.values, model.bias.values[0]))
print(
  "==> Actual function:\t" + polynomialDescription(targetWeights.values, targetBias.values[0]))
