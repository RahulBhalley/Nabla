// Derivative rules receive tangents that may be the rank 0 `zero`, so each pullback
// first expands its argument to the output's shape.

extension Tensor where Element: FloatingElement {
  /// Repeats size 1 and missing leading axes to reach `target`.
  @differentiable(reverse)
  public func expanded(to target: [Int]) -> Tensor {
    if target == shape { return self }
    return Tensor(shape: target, values: broadcastOffsets(from: shape, to: target).map { values[$0] })
  }

  /// The reverse of `expanded(to:)`: adds up the axes that were repeated.
  func summed(to target: [Int]) -> Tensor {
    if target == shape { return self }
    var result = Array(repeating: Element.zeroValue, count: elementCount(target))
    for (value, offset) in zip(values, broadcastOffsets(from: target, to: shape)) {
      result[offset] += value
    }
    return Tensor(shape: target, values: result)
  }

  func map(_ transform: (Element) -> Element) -> Tensor {
    Tensor(shape: shape, values: values.map(transform))
  }

  /// Applies `combine` elementwise with broadcasting.
  static func zipped(_ a: Tensor, _ b: Tensor, _ combine: (Element, Element) -> Element) -> Tensor {
    if a.shape == b.shape {
      return Tensor(shape: a.shape, values: Swift.zip(a.values, b.values).map { combine($0, $1) })
    }
    let shape = broadcastShape(a.shape, b.shape)
    let left = a.expanded(to: shape).values
    let right = b.expanded(to: shape).values
    return Tensor(shape: shape, values: Swift.zip(left, right).map { combine($0, $1) })
  }

  @derivative(of: expanded)
  @usableFromInline
  func vjpExpanded(to target: [Int]) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let source = shape
    return (expanded(to: target), { v in v.expanded(to: target).summed(to: source) })
  }
}
