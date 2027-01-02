extension Tensor where Element: FloatingElement {
  /// The same elements in a new shape.
  @differentiable(reverse)
  public func reshaped(to newShape: [Int]) -> Tensor { Tensor(shape: newShape, storage: storage) }

  /// Reorders the axes. Without an argument, reverses them.
  @differentiable(reverse)
  public func transposed(_ permutation: [Int]? = nil) -> Tensor {
    let order = permutation ?? Array((0..<rank).reversed())
    precondition(order.sorted() == Array(0..<rank), "\(order) is not a permutation of rank \(rank)")
    let strides = rowMajorStrides(shape)
    let newShape = order.map { shape[$0] }
    if let result = gpuStrided(newShape, order.map { strides[$0] }) { return result }
    let offsets = sourceOffsets(shape: newShape, strides: order.map { strides[$0] })
    return Tensor(shape: newShape, values: Element.gather(values, at: offsets))
  }

  /// Swaps the last two axes.
  func matrixTransposed() -> Tensor {
    var order = Array(0..<rank)
    order.swapAt(rank - 2, rank - 1)
    return transposed(order)
  }

  private func sliceLayout(_ range: Range<Int>, axis: Int) -> (
    axis: Int, shape: [Int], strides: [Int], start: Int
  ) {
    let axis = normalized(axis: axis)
    precondition(
      range.lowerBound >= 0 && range.upperBound <= shape[axis],
      "range \(range) is outside axis \(axis) of shape \(shape)")
    let strides = rowMajorStrides(shape)
    var newShape = shape
    newShape[axis] = range.count
    return (axis, newShape, strides, range.lowerBound * strides[axis])
  }

  /// The elements whose index along `axis` lies in `range`.
  @differentiable(reverse)
  public func slice(_ range: Range<Int>, axis: Int = 0) -> Tensor {
    let layout = sliceLayout(range, axis: axis)
    if let result = gpuStrided(layout.shape, layout.strides, start: layout.start) { return result }
    let offsets = sourceOffsets(shape: layout.shape, strides: layout.strides, start: layout.start)
    return Tensor(shape: layout.shape, values: Element.gather(values, at: offsets))
  }

  /// Joins `self` and `other` along `axis`.
  @differentiable(reverse)
  public func concatenated(with other: Tensor, axis: Int = 0) -> Tensor {
    let axis = normalized(axis: axis)
    var expected = shape
    expected[axis] = other.rank == rank ? other.shape[axis] : -1
    precondition(other.shape == expected, "cannot join \(shape) and \(other.shape) on axis \(axis)")
    let outer = elementCount(Array(shape[..<axis]))
    let leftBlock = elementCount(Array(shape[axis...]))
    let rightBlock = elementCount(Array(other.shape[axis...]))
    var newShape = shape
    newShape[axis] += other.shape[axis]
    if let result = Tensor.gpuJoined(
      self, other, leftBlock: leftBlock, rightBlock: rightBlock, shape: newShape)
    {
      return result
    }
    let (left, right) = (values, other.values)
    var result = [Element]()
    result.reserveCapacity(count + other.count)
    for i in 0..<outer {
      result += left[i * leftBlock..<(i + 1) * leftBlock]
      result += right[i * rightBlock..<(i + 1) * rightBlock]
    }
    return Tensor(shape: newShape, values: result)
  }

  @derivative(of: reshaped)
  @usableFromInline
  func vjpReshaped(to newShape: [Int]) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let old = shape
    return (reshaped(to: newShape), { v in v.expanded(to: newShape).reshaped(to: old) })
  }

  @derivative(of: transposed)
  @usableFromInline
  func vjpTransposed(_ permutation: [Int]?) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let order = permutation ?? Array((0..<rank).reversed())
    var inverse = order
    for (new, old) in order.enumerated() { inverse[old] = new }
    let value = transposed(order)
    let out = value.shape
    return (value, { v in v.expanded(to: out).transposed(inverse) })
  }

  @derivative(of: slice)
  @usableFromInline
  func vjpSlice(_ range: Range<Int>, axis: Int) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let layout = sliceLayout(range, axis: axis)
    let old = shape
    return (slice(range, axis: axis), { v in
      let v = v.expanded(to: layout.shape)
      if let result = v.gpuPlaced(into: old, first: range.lowerBound, axis: layout.axis) {
        return result
      }
      let offsets = sourceOffsets(shape: layout.shape, strides: layout.strides, start: layout.start)
      let placed = Element.scatterAdd(v.values, at: offsets, count: elementCount(old))
      return Tensor(shape: old, values: placed)
    })
  }

  @derivative(of: concatenated)
  @usableFromInline
  func vjpConcatenated(with other: Tensor, axis: Int) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Tensor)
  ) {
    let axis = normalized(axis: axis)
    let value = concatenated(with: other, axis: axis)
    let out = value.shape
    let split = shape[axis]
    let end = out[axis]
    return (value, { v in
      let v = v.expanded(to: out)
      return (v.slice(0..<split, axis: axis), v.slice(split..<end, axis: axis))
    })
  }
}

extension Tensor where Element: FloatingElement {
  /// Joins many tensors along `axis`, last first with `backwards`. Collecting the steps of a
  /// loop in an array and joining them once takes far less time and memory than joining
  /// inside the loop.
  @differentiable(reverse, wrt: tensors)
  public static func concatenated(
    _ tensors: [Tensor], axis: Int = 0, backwards: Bool = false
  ) -> Tensor {
    precondition(!tensors.isEmpty, "there is nothing to join")
    var parts = backwards ? tensors.reversed() : tensors
    // Neighbours are joined in pairs, so every element is copied about log2(count) times.
    while parts.count > 1 {
      parts = stride(from: 0, to: parts.count, by: 2).map {
        $0 + 1 < parts.count ? parts[$0].concatenated(with: parts[$0 + 1], axis: axis) : parts[$0]
      }
    }
    return parts[0]
  }

  @derivative(of: concatenated(_:axis:backwards:), wrt: tensors)
  @usableFromInline
  static func vjpConcatenated(_ tensors: [Tensor], axis: Int, backwards: Bool) -> (
    value: Tensor, pullback: (Tensor) -> [Tensor].TangentVector
  ) {
    let value = concatenated(tensors, axis: axis, backwards: backwards)
    let out = value.shape
    let axis = value.normalized(axis: axis)
    let sizes = tensors.map { $0.shape[axis] }
    return (value, { v in
      let v = v.expanded(to: out)
      var slices = [Tensor](repeating: .zero, count: sizes.count)
      var start = 0
      for index in backwards ? Array(sizes.indices.reversed()) : Array(sizes.indices) {
        slices[index] = v.slice(start..<start + sizes[index], axis: axis)
        start += sizes[index]
      }
      return [Tensor].TangentVector(slices)
    })
  }
}
