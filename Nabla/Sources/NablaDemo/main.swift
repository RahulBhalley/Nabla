import Nabla

@Model
struct Linear {
  var weight: Tensor<Float>
  @noDerivative let name: String = "linear"

  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>) -> Tensor<Float> { matmul(input, weight) }
}

@Model
struct TwoLayer {
  var first: Linear
  var second: Linear

  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>) -> Tensor<Float> { second(first(input)) }
}

// Learn y = 2a - 3b.
let x = Tensor<Float>(shape: [4, 2], values: [1, 0, 0, 1, 1, 1, 2, 1])
let y = Tensor<Float>(shape: [4, 1], values: [2, -3, -1, 1])
var model = TwoLayer(
  first: Linear(weight: Tensor<Float>(shape: [2, 2], values: [0.5, 0.1, -0.2, 0.4])),
  second: Linear(weight: Tensor<Float>(shape: [2, 1], values: [0.3, -0.1])))

for step in 0...300 {
  var (loss, gradient) = valueWithGradient(at: model) { meanSquaredError($0(x), y) }
  if step % 100 == 0 { print("step \(step) loss \(loss)") }
  gradient.combine(gradient) { value, _ in value = value * -0.05 }
  model.move(by: gradient)
}
print("predictions:", model(x).values, "targets:", y.values)
