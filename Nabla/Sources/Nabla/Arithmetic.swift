extension Tensor: AdditiveArithmetic where Element: FloatingElement {
  /// Rank 0, so that it combines with a tensor of any shape.
  public static var zero: Tensor { Tensor(0) }

  @differentiable(reverse)
  public static func + (lhs: Tensor, rhs: Tensor) -> Tensor { zipped(lhs, rhs, .add) }
  @differentiable(reverse)
  public static func - (lhs: Tensor, rhs: Tensor) -> Tensor { zipped(lhs, rhs, .subtract) }
}

extension Tensor: Differentiable where Element: FloatingElement {
  public typealias TangentVector = Tensor

  public mutating func move(by offset: Tensor) {
    let moved = self + offset
    precondition(moved.shape == shape, "cannot move shape \(shape) by shape \(offset.shape)")
    self = moved
  }
}

extension Tensor where Element: FloatingElement {
  /// Elementwise product with broadcasting. `matmul` is the matrix product.
  @differentiable(reverse)
  public static func * (lhs: Tensor, rhs: Tensor) -> Tensor { zipped(lhs, rhs, .multiply) }
  @differentiable(reverse)
  public static func / (lhs: Tensor, rhs: Tensor) -> Tensor { zipped(lhs, rhs, .divide) }
  @differentiable(reverse)
  public static func * (lhs: Tensor, rhs: Element) -> Tensor { lhs.map(.multiply(rhs)) }
  @differentiable(reverse)
  public static func / (lhs: Tensor, rhs: Element) -> Tensor { lhs.map(.divide(rhs)) }
  @differentiable(reverse)
  public static prefix func - (x: Tensor) -> Tensor { x.map(.negate) }

  @derivative(of: +)
  @usableFromInline
  static func vjpAdd(lhs: Tensor, rhs: Tensor) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Tensor)
  ) {
    let value = lhs + rhs
    let (a, b, out) = (lhs.shape, rhs.shape, value.shape)
    return (value, { v in
      let v = v.expanded(to: out)
      return (v.summed(to: a), v.summed(to: b))
    })
  }

  @derivative(of: -)
  @usableFromInline
  static func vjpSubtract(lhs: Tensor, rhs: Tensor) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Tensor)
  ) {
    let value = lhs - rhs
    let (a, b, out) = (lhs.shape, rhs.shape, value.shape)
    return (value, { v in
      let v = v.expanded(to: out)
      return (v.summed(to: a), -v.summed(to: b))
    })
  }

  @derivative(of: *)
  @usableFromInline
  static func vjpMultiply(lhs: Tensor, rhs: Tensor) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Tensor)
  ) {
    let value = lhs * rhs
    let out = value.shape
    return (value, { v in
      let v = v.expanded(to: out)
      return ((v * rhs).summed(to: lhs.shape), (v * lhs).summed(to: rhs.shape))
    })
  }

  @derivative(of: /)
  @usableFromInline
  static func vjpDivide(lhs: Tensor, rhs: Tensor) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Tensor)
  ) {
    let value = lhs / rhs
    let out = value.shape
    return (value, { v in
      let v = v.expanded(to: out)
      return ((v / rhs).summed(to: lhs.shape), (-(v * value) / rhs).summed(to: rhs.shape))
    })
  }

  @derivative(of: *, wrt: lhs)
  @usableFromInline
  static func vjpScaleTensor(lhs: Tensor, rhs: Element) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    (lhs * rhs, { v in v.expanded(to: lhs.shape) * rhs })
  }

  @derivative(of: /, wrt: lhs)
  @usableFromInline
  static func vjpDivideTensorByScalar(lhs: Tensor, rhs: Element) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    (lhs / rhs, { v in v.expanded(to: lhs.shape) / rhs })
  }

  @derivative(of: *)
  @usableFromInline
  static func vjpScale(lhs: Tensor, rhs: Element) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Element)
  ) {
    return (lhs * rhs, { v in
      let v = v.expanded(to: lhs.shape)
      return (v * rhs, Element.total((v * lhs).values))
    })
  }

  @derivative(of: /)
  @usableFromInline
  static func vjpDivideByScalar(lhs: Tensor, rhs: Element) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Element)
  ) {
    let value = lhs / rhs
    return (value, { v in
      let v = v.expanded(to: lhs.shape)
      return (v / rhs, -Element.total((v * value).values) / rhs)
    })
  }

  @derivative(of: -)
  @usableFromInline
  static func vjpNegate(x: Tensor) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    (-x, { v in -v.expanded(to: x.shape) })
  }
}
