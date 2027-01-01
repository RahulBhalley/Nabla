@differentiable(reverse)
public func meanSquaredError<Element: FloatingElement>(
  _ prediction: Tensor<Element>, _ target: Tensor<Element>
) -> Element {
  precondition(
    withoutDerivative(at: prediction.shape) == withoutDerivative(at: target.shape),
    "prediction and target shapes differ")
  let difference = prediction - target
  return (difference * difference).mean().item()
}
