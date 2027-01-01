import Nabla
import Testing

@Model
struct Affine {
  var weight: Tensor<Float>
  var bias: Tensor<Float>
  @noDerivative var calls: Int = 0

  @differentiable(reverse)
  func callAsFunction(_ x: Tensor<Float>) -> Tensor<Float> { matmul(x, weight) + bias }
}

@Model
struct Stack {
  var inner: Affine
  var outer: Affine

  @differentiable(reverse)
  func callAsFunction(_ x: Tensor<Float>) -> Tensor<Float> { outer(inner(x).tanh()) }
}

@Suite struct ModelTests {
  @Test func nestedModelLearnsXOR() {
    var generator = SeededGenerator(seed: 3)
    func layer(_ inputs: Int, _ outputs: Int) -> Affine {
      Affine(
        weight: .randomNormal([inputs, outputs], using: &generator), bias: .zeros([outputs]))
    }
    var model = Stack(inner: layer(2, 8), outer: layer(8, 1))
    let x = Tensor<Float>(shape: [4, 2], values: [0, 0, 0, 1, 1, 0, 1, 1])
    let y = Tensor<Float>(shape: [4, 1], values: [0, 1, 1, 0])
    for _ in 0..<500 {
      var step = gradient(at: model) { meanSquaredError($0(x), y) }
      step.combine(step) { value, _ in value = value * -0.2 }
      model.move(by: step)
    }
    #expect(meanSquaredError(model(x), y) < 0.01)
    #expect(model.inner.bias.shape == [8])
  }
}
