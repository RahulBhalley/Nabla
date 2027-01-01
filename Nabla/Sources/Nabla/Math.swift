extension Tensor where Element: FloatingElement {
  @differentiable(reverse)
  public func exp() -> Tensor { map(Element.exponential) }
  @differentiable(reverse)
  public func log() -> Tensor { map(Element.logarithm) }
  @differentiable(reverse)
  public func sqrt() -> Tensor { map { $0.squareRoot() } }
  @differentiable(reverse)
  public func tanh() -> Tensor { map(Element.hyperbolicTangent) }
  @differentiable(reverse)
  public func relu() -> Tensor { map { $0 > 0 ? $0 : 0 } }
  @differentiable(reverse)
  public func sigmoid() -> Tensor { map { 1 / (1 + Element.exponential(-$0)) } }
  @differentiable(reverse, wrt: self)
  public func pow(_ exponent: Element) -> Tensor { map { Element.power($0, exponent) } }

  /// Shared shape of every elementwise derivative: tangent times the local slope.
  private func elementwise(_ value: Tensor, slope: @escaping () -> Tensor) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    let shape = self.shape
    return (value, { v in v.expanded(to: shape) * slope() })
  }

  @derivative(of: exp)
  @usableFromInline
  func vjpExp() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let value = exp()
    return elementwise(value) { value }
  }

  @derivative(of: log)
  @usableFromInline
  func vjpLog() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    elementwise(log()) { self.map { 1 / $0 } }
  }

  @derivative(of: sqrt)
  @usableFromInline
  func vjpSqrt() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let value = sqrt()
    return elementwise(value) { value.map { 1 / (2 * $0) } }
  }

  @derivative(of: tanh)
  @usableFromInline
  func vjpTanh() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let value = tanh()
    return elementwise(value) { value.map { 1 - $0 * $0 } }
  }

  @derivative(of: relu)
  @usableFromInline
  func vjpRelu() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    elementwise(relu()) { self.map { $0 > 0 ? 1 : 0 } }
  }

  @derivative(of: sigmoid)
  @usableFromInline
  func vjpSigmoid() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let value = sigmoid()
    return elementwise(value) { value.map { $0 * (1 - $0) } }
  }

  @derivative(of: pow, wrt: self)
  @usableFromInline
  func vjpPow(_ exponent: Element) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    elementwise(pow(exponent)) { self.map { exponent * Element.power($0, exponent - 1) } }
  }
}
