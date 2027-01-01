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

/// Mean cross entropy of `[batch, classes]` logits against integer labels.
@differentiable(reverse, wrt: logits)
public func softmaxCrossEntropy<Element: FloatingElement>(
  logits: Tensor<Element>, labels: Tensor<Int32>
) -> Element {
  let shape = withoutDerivative(at: logits.shape)
  precondition(
    shape.count == 2 && labels.shape == [shape[0]] && shape[0] > 0,
    "logits \(shape) need labels of shape [batch], got \(labels.shape)")
  let targets: Tensor<Element> = oneHot(labels, classes: shape[1])
  // Divide as a tensor: generic scalar division has no derivative.
  return ((logits.logSoftmax() * targets).sum() / Element(-shape[0])).item()
}

/// Mean binary cross entropy of logits against targets in 0...1.
@differentiable(reverse, wrt: logits)
public func binaryCrossEntropy<Element: FloatingElement>(
  logits: Tensor<Element>, targets: Tensor<Element>
) -> Element {
  precondition(
    logits.shape == targets.shape && logits.count > 0, "logits and targets shapes differ")
  var total: Element = 0
  for (z, y) in zip(logits.values, targets.values) {
    total += max(z, 0) - z * y + Element.logarithm(1 + Element.exponential(-abs(z)))
  }
  return total / Element(logits.count)
}

@derivative(of: binaryCrossEntropy, wrt: logits)
@usableFromInline
func vjpBinaryCrossEntropy<Element: FloatingElement>(
  logits: Tensor<Element>, targets: Tensor<Element>
) -> (value: Element, pullback: (Element) -> Tensor<Element>) {
  let value = binaryCrossEntropy(logits: logits, targets: targets)
  let count = Element(logits.count)
  return (value, { v in (logits.sigmoid() - targets) * (v / count) })
}
