extension Tensor where Element: FloatingElement {
  /// Picks rows (entries along axis 0), in the order given. Repeats are allowed.
  @differentiable(reverse)
  public func rows(_ indices: [Int32]) -> Tensor {
    precondition(rank >= 1, "rows() needs at least one axis")
    let width = elementCount(Array(shape.dropFirst()))
    let values = self.values
    var result = [Element]()
    result.reserveCapacity(indices.count * width)
    for index in indices {
      let row = Int(index)
      precondition(row >= 0 && row < shape[0], "row \(row) is outside shape \(shape)")
      result += values[row * width..<(row + 1) * width]
    }
    return Tensor(shape: [indices.count] + shape.dropFirst(), values: result)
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
      let tangent = v.values
      var result = [Element](repeating: 0, count: elementCount(source))
      for (position, index) in indices.enumerated() {
        for k in 0..<width { result[Int(index) * width + k] += tangent[position * width + k] }
      }
      return Tensor(shape: source, values: result)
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
