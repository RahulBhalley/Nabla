// Derivative rules receive tangents that may be the rank 0 `zero`, so each pullback
// first expands its argument to the output's shape.

extension Tensor where Element: FloatingElement {
  /// Repeats size 1 and missing leading axes to reach `target`.
  @differentiable(reverse)
  public func expanded(to target: [Int]) -> Tensor {
    if target == shape { return self }
    if let strides = broadcastStrides(from: shape, to: target), let result = gpuStrided(target, strides) {
      return result
    }
    let offsets = broadcastOffsets(from: shape, to: target)
    return Tensor(shape: target, values: Element.gather(values, at: offsets))
  }

  /// The reverse of `expanded(to:)`: adds up the axes that were repeated.
  func summed(to target: [Int]) -> Tensor {
    if target == shape { return self }
    if let result = gpuSummed(to: target) { return result }
    // Adding up everything needs no index table.
    if elementCount(target) == 1 && target.count <= rank {
      return Tensor(shape: target, values: [Element.total(values)])
    }
    let offsets = broadcastOffsets(from: target, to: shape)
    return Tensor(
      shape: target,
      values: Element.scatterAdd(values, at: offsets, count: elementCount(target)))
  }

  func map(_ operation: UnaryOperation<Element>) -> Tensor {
    if let result = gpuApply(operation) { return result }
    return Tensor(shape: shape, values: Element.apply(operation, to: values))
  }

  /// Applies `operation` elementwise with broadcasting.
  static func zipped(_ a: Tensor, _ b: Tensor, _ operation: BinaryOperation) -> Tensor {
    let shape = a.shape == b.shape ? a.shape : broadcastShape(a.shape, b.shape)
    if let result = gpuCombine(a, b, operation, shape: shape) { return result }
    let left = a.expanded(to: shape).values
    let right = b.expanded(to: shape).values
    return Tensor(shape: shape, values: Element.combine(left, right, operation))
  }

  @derivative(of: expanded)
  @usableFromInline
  func vjpExpanded(to target: [Int]) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let source = shape
    return (expanded(to: target), { v in v.expanded(to: target).summed(to: source) })
  }
}
