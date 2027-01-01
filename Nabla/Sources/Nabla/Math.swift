extension Tensor where Element: FloatingElement {
  @differentiable(reverse)
  public func exp() -> Tensor { map(.exp) }
  @differentiable(reverse)
  public func log() -> Tensor { map(.log) }
  @differentiable(reverse)
  public func sqrt() -> Tensor { map(.sqrt) }
  @differentiable(reverse)
  public func tanh() -> Tensor { map(.tanh) }
  @differentiable(reverse)
  public func relu() -> Tensor { map(.relu) }
  @differentiable(reverse)
  public func sigmoid() -> Tensor { map(.sigmoid) }
  @differentiable(reverse, wrt: self)
  public func pow(_ exponent: Element) -> Tensor { map(.power(exponent)) }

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
    elementwise(log()) { self.map(.reciprocal) }
  }

  @derivative(of: sqrt)
  @usableFromInline
  func vjpSqrt() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let value = sqrt()
    return elementwise(value) { value.map(.halfReciprocal) }
  }

  @derivative(of: tanh)
  @usableFromInline
  func vjpTanh() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let value = tanh()
    return elementwise(value) { value.map(.oneMinusSquare) }
  }

  @derivative(of: relu)
  @usableFromInline
  func vjpRelu() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    elementwise(relu()) { self.map(.isPositive) }
  }

  @derivative(of: sigmoid)
  @usableFromInline
  func vjpSigmoid() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let value = sigmoid()
    return elementwise(value) { value.map(.sigmoidSlope) }
  }

  @derivative(of: pow, wrt: self)
  @usableFromInline
  func vjpPow(_ exponent: Element) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    elementwise(pow(exponent)) { self.map(.powerSlope(exponent)) }
  }
}
