func elementCount(_ shape: [Int]) -> Int { shape.reduce(1, *) }

func rowMajorStrides(_ shape: [Int]) -> [Int] {
  var strides = Array(repeating: 1, count: shape.count)
  for axis in stride(from: shape.count - 2, through: 0, by: -1) {
    strides[axis] = strides[axis + 1] * shape[axis + 1]
  }
  return strides
}

/// Source positions visited when walking `shape` with the given source strides.
/// Broadcasting (stride 0), transposing and slicing are all instances of this.
func sourceOffsets(shape: [Int], strides: [Int], start: Int = 0) -> [Int] {
  let total = elementCount(shape)
  var offsets = [Int]()
  offsets.reserveCapacity(total)
  var index = Array(repeating: 0, count: shape.count)
  var offset = start
  for _ in 0..<total {
    offsets.append(offset)
    var axis = shape.count - 1
    while axis >= 0 {
      index[axis] += 1
      offset += strides[axis]
      if index[axis] < shape[axis] { break }
      offset -= strides[axis] * shape[axis]
      index[axis] = 0
      axis -= 1
    }
  }
  return offsets
}

/// NumPy rules: align shapes from the right; sizes must match or be 1.
func broadcastShape(_ a: [Int], _ b: [Int]) -> [Int] {
  let rank = max(a.count, b.count)
  var result = Array(repeating: 1, count: rank)
  for axis in 0..<rank {
    let x = axis < rank - a.count ? 1 : a[axis - (rank - a.count)]
    let y = axis < rank - b.count ? 1 : b[axis - (rank - b.count)]
    precondition(x == y || x == 1 || y == 1, "shapes \(a) and \(b) cannot be broadcast")
    result[axis] = x == 1 ? y : x
  }
  return result
}

/// For each element of `target`, the position in `source` it is broadcast from.
func broadcastOffsets(from source: [Int], to target: [Int]) -> [Int] {
  precondition(
    source.count <= target.count && broadcastShape(source, target) == target,
    "shape \(source) cannot be broadcast to \(target)")
  let padding = target.count - source.count
  let sourceStrides = rowMajorStrides(source)
  let strides = (0..<target.count).map { axis -> Int in
    if axis < padding || source[axis - padding] == 1 { return 0 }
    return sourceStrides[axis - padding]
  }
  return sourceOffsets(shape: target, strides: strides)
}
