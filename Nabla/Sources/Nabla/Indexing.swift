extension Tensor where Element: FloatingElement {
  /// Picks rows (entries along axis 0), in the order given. Repeats are allowed.
  @differentiable(reverse)
  public func rows(_ indices: [Int32]) -> Tensor {
    precondition(rank >= 1, "rows() needs at least one axis")
    let width = elementCount(Array(shape.dropFirst()))
    for row in indices {
      precondition(row >= 0 && row < shape[0], "row \(row) is outside shape \(shape)")
    }
    let newShape = [indices.count] + shape.dropFirst()
    if let result = gpuTaken(indices, width: width, shape: newShape) { return result }
    let values = self.values
    var result = [Element]()
    result.reserveCapacity(indices.count * width)
    for index in indices {
      let row = Int(index)
      result += values[row * width..<(row + 1) * width]
    }
    return Tensor(shape: newShape, values: result)
  }

  @derivative(of: rows)
  @usableFromInline
  func vjpRows(_ indices: [Int32]) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let source = shape
    let value = rows(indices)
    let out = value.shape
    let width = elementCount(Array(source.dropFirst()))
    return (value, { v in
      let v = v.expanded(to: out)
      if let result = v.gpuUntaken(indices, width: width, full: source) { return result }
      let tangent = v.values
      var result = [Element](repeating: 0, count: elementCount(source))
      for (position, index) in indices.enumerated() {
        for k in 0..<width { result[Int(index) * width + k] += tangent[position * width + k] }
      }
      return Tensor(shape: source, values: result)
    })
  }
}

extension Tensor where Element: FloatingElement {
  /// `[count, ...]` zeros with row `k` of this tensor added into row `segments[k]`.
  @differentiable(reverse, wrt: self)
  public func segmentSum(_ segments: [Int32], count: Int) -> Tensor {
    reducedSegments(segments, count: count, largest: false)
  }

  @derivative(of: segmentSum, wrt: self)
  @usableFromInline
  func vjpSegmentSum(_ segments: [Int32], count: Int) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    let shape = [count] + self.shape.dropFirst()
    return (segmentSum(segments, count: count), { $0.expanded(to: shape).rows(segments) })
  }

  /// The largest values among the rows of each segment, and -infinity for an empty one. It has
  /// no derivative.
  public func segmentMax(_ segments: [Int32], count: Int) -> Tensor {
    reducedSegments(segments, count: count, largest: true)
  }

  private func reducedSegments(_ segments: [Int32], count: Int, largest: Bool) -> Tensor {
    precondition(
      rank >= 1 && segments.count == shape[0], "need one segment per row of shape \(shape)")
    precondition(segments.allSatisfy { $0 >= 0 && $0 < count }, "a segment is outside 0..<\(count)")
    let width = elementCount(Array(shape.dropFirst()))
    let full = [count] + shape.dropFirst()
    if let result = gpuUntaken(segments, width: width, full: full, largest: largest) {
      return result
    }
    let values = self.values
    var result = [Element](repeating: largest ? -.infinity : 0, count: count * width)
    for (k, segment) in segments.enumerated() {
      let (from, to) = (k * width, Int(segment) * width)
      for i in 0..<width {
        result[to + i] =
          largest ? Swift.max(result[to + i], values[from + i]) : result[to + i] + values[from + i]
      }
    }
    return Tensor(shape: full, values: result)
  }
}

extension Tensor where Element: FloatingElement {
  /// Column `labels[row]` of each row of `[rows, classes]`, or 0 where the label is negative.
  @differentiable(reverse, wrt: self)
  public func picked(_ labels: [Int32]) -> Tensor {
    precondition(
      rank == 2 && labels.count == shape[0], "\(shape) needs one label per row, got \(labels.count)")
    let classes = shape[1]
    precondition(labels.allSatisfy { $0 < classes }, "a label is outside 0..<\(classes)")
    let places = labels.enumerated().map { row, label in
      label < 0 ? -1 : row * classes + Int(label)
    }
    if let result = gpuPicked(places) { return result }
    let values = self.values
    return Tensor(shape: [labels.count], values: places.map { $0 < 0 ? 0 : values[$0] })
  }

  @derivative(of: picked, wrt: self)
  @usableFromInline
  func vjpPicked(_ labels: [Int32]) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let full = shape
    return (picked(labels), { v in
      let v = v.expanded(to: [labels.count])
      if let result = v.gpuUnpicked(labels, into: full) { return result }
      var result = [Element](repeating: 0, count: elementCount(full))
      for (row, (value, label)) in zip(v.values, labels).enumerated() where label >= 0 {
        result[row * full[1] + Int(label)] = value
      }
      return Tensor(shape: full, values: result)
    })
  }
}

/// A `[labels.count, classes]` tensor with a 1 at each label.
public func oneHot<Element: FloatingElement>(_ labels: Tensor<Int32>, classes: Int) -> Tensor<Element> {
  precondition(labels.rank == 1, "labels must be rank 1, got \(labels.shape)")
  var values = [Element](repeating: 0, count: labels.count * classes)
  for (row, label) in labels.values.enumerated() {
    precondition(label >= 0 && label < classes, "label \(label) is outside 0..<\(classes)")
    values[row * classes + Int(label)] = 1
  }
  return Tensor(shape: [labels.count, classes], values: values)
}
