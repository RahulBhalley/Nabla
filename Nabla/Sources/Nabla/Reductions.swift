extension Tensor where Element: FloatingElement {
  /// The shape with `axes` (all when nil) collapsed to 1, and without them.
  private func reducedShapes(_ axes: [Int]?) -> (kept: [Int], dropped: [Int]) {
    let chosen = Set(axes?.map { normalized(axis: $0) } ?? Array(0..<rank))
    let kept = (0..<rank).map { chosen.contains($0) ? 1 : shape[$0] }
    let dropped = (0..<rank).filter { !chosen.contains($0) }.map { shape[$0] }
    return (kept, dropped)
  }

  @differentiable(reverse)
  public func sum(axes: [Int]? = nil, keepDimensions: Bool = false) -> Tensor {
    let shapes = reducedShapes(axes)
    let total = summed(to: shapes.kept)
    return keepDimensions ? total : total.reshaped(to: shapes.dropped)
  }

  @differentiable(reverse)
  public func mean(axes: [Int]? = nil, keepDimensions: Bool = false) -> Tensor {
    let size = withoutDerivative(at: averagedCount(axes))
    precondition(size > 0, "mean of no elements")
    return sum(axes: axes, keepDimensions: keepDimensions) / size
  }

  private func averagedCount(_ axes: [Int]?) -> Element {
    let chosen = Set(axes?.map { normalized(axis: $0) } ?? Array(0..<rank))
    return Element(chosen.reduce(1) { $0 * shape[$1] })
  }

  /// The single element of a tensor that holds exactly one.
  @differentiable(reverse)
  public func item() -> Element {
    precondition(count == 1, "item() needs one element, shape is \(shape)")
    return values[0]
  }

  /// Splits the shape around `axis` into (before, size, after).
  private func blocks(_ axis: Int) -> (outer: Int, size: Int, inner: Int) {
    (elementCount(Array(shape[..<axis])), shape[axis], elementCount(Array(shape[(axis + 1)...])))
  }

  /// The largest value along `axis`.
  @differentiable(reverse)
  public func max(axis: Int) -> Tensor {
    let axis = normalized(axis: axis)
    let (outer, size, inner) = blocks(axis)
    precondition(size > 0, "max over an empty axis")
    var result = [Element]()
    for o in 0..<outer {
      for i in 0..<inner {
        var best = values[o * size * inner + i]
        for k in 1..<size {
          let value = values[(o * size + k) * inner + i]
          if value > best || value.isNaN { best = value }
        }
        result.append(best)
      }
    }
    var newShape = shape
    newShape.remove(at: axis)
    return Tensor(shape: newShape, values: result)
  }

  /// The position of the first largest value along `axis`.
  public func argmax(axis: Int) -> Tensor<Int32> {
    let axis = normalized(axis: axis)
    let (outer, size, inner) = blocks(axis)
    precondition(size > 0, "argmax over an empty axis")
    var result = [Int32]()
    for o in 0..<outer {
      for i in 0..<inner {
        var best = 0
        for k in 1..<size
        where values[(o * size + k) * inner + i] > values[(o * size + best) * inner + i] {
          best = k
        }
        result.append(Int32(best))
      }
    }
    var newShape = shape
    newShape.remove(at: axis)
    return Tensor<Int32>(shape: newShape, values: result)
  }

  @derivative(of: sum)
  @usableFromInline
  func vjpSum(axes: [Int]?, keepDimensions: Bool) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    let shapes = reducedShapes(axes)
    let value = sum(axes: axes, keepDimensions: keepDimensions)
    let (source, out) = (shape, value.shape)
    return (value, { v in v.expanded(to: out).reshaped(to: shapes.kept).expanded(to: source) })
  }

  @derivative(of: item)
  @usableFromInline
  func vjpItem() -> (value: Element, pullback: (Element) -> Tensor) {
    let shape = self.shape
    return (item(), { v in Tensor(shape: shape, repeating: v) })
  }

  /// Ties share the gradient equally.
  @derivative(of: max)
  @usableFromInline
  func vjpMax(axis: Int) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let axis = normalized(axis: axis)
    let value = max(axis: axis)
    var kept = shape
    kept[axis] = 1
    let source = shape
    let out = value.shape
    let isBest = Tensor.zipped(self, value.reshaped(to: kept)) { $0 == $1 ? 1 : 0 }
    let ties = isBest.summed(to: kept)
    return (value, { v in
      v.expanded(to: out).reshaped(to: kept).expanded(to: source) * (isBest / ties)
    })
  }
}
