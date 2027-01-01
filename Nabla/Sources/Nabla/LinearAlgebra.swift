/// Matrix product over the last two axes. Leading axes are broadcast as batches.
@differentiable(reverse)
public func matmul<Element: FloatingElement>(
  _ a: Tensor<Element>, _ b: Tensor<Element>
) -> Tensor<Element> {
  precondition(
    a.rank >= 2 && b.rank >= 2 && a.shape[a.rank - 1] == b.shape[b.rank - 2],
    "cannot multiply \(a.shape) by \(b.shape)")
  let (rows, inner, columns) = (a.shape[a.rank - 2], a.shape[a.rank - 1], b.shape[b.rank - 1])
  let batch = broadcastShape(Array(a.shape.dropLast(2)), Array(b.shape.dropLast(2)))
  let left = a.expanded(to: batch + [rows, inner]).values
  let right = b.expanded(to: batch + [inner, columns]).values
  var result = [Element](repeating: 0, count: elementCount(batch) * rows * columns)
  for n in 0..<elementCount(batch) {
    for row in 0..<rows {
      let out = (n * rows + row) * columns
      for k in 0..<inner {
        let x = left[(n * rows + row) * inner + k]
        let from = (n * inner + k) * columns
        for column in 0..<columns { result[out + column] += x * right[from + column] }
      }
    }
  }
  return Tensor(shape: batch + [rows, columns], values: result)
}

@derivative(of: matmul)
@usableFromInline
func vjpMatmul<Element: FloatingElement>(_ a: Tensor<Element>, _ b: Tensor<Element>) -> (
  value: Tensor<Element>, pullback: (Tensor<Element>) -> (Tensor<Element>, Tensor<Element>)
) {
  let value = matmul(a, b)
  let out = value.shape
  return (value, { v in
    let v = v.expanded(to: out)
    return (
      matmul(v, b.matrixTransposed()).summed(to: a.shape),
      matmul(a.matrixTransposed(), v).summed(to: b.shape))
  })
}
