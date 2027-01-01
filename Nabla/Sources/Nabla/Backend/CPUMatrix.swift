import Dispatch

// Our CPU matrix multiply: a 4 row by 16 column register tile, blocked over the inner
// dimension, with groups of rows spread across cores.

private let rowsPerTile = 4
private let columnsPerTile = 16
private let innerBlock = 256
/// Below this many multiply-adds, starting threads costs more than it saves.
private let parallelWork = 500_000

/// `result[batch, rows, columns] += left[batch, rows, inner] * right[batch, inner, columns]`,
/// all contiguous and row-major.
func cpuMatrixProduct<T: BinaryFloatingPoint & SIMDScalar & Sendable>(
  _ left: [T], _ right: [T], batches: Int, rows: Int, inner: Int, columns: Int
) -> [T] {
  var result = [T](repeating: 0, count: batches * rows * columns)
  if result.isEmpty || inner == 0 { return result }
  left.withUnsafeBufferPointer { a in
    right.withUnsafeBufferPointer { b in
      result.withUnsafeMutableBufferPointer { c in
        // Each task writes its own rows of `c`, so the pointers can be shared.
        nonisolated(unsafe) let a = a.baseAddress!
        nonisolated(unsafe) let b = b.baseAddress!
        nonisolated(unsafe) let c = c.baseAddress!
        for batch in 0..<batches {
          let groups = (rows + rowsPerTile - 1) / rowsPerTile
          let body: @Sendable (Int) -> Void = { group in
            let first = group * rowsPerTile
            multiplyRows(
              a + batch * rows * inner + first * inner, b + batch * inner * columns,
              c + batch * rows * columns + first * columns,
              rows: min(rowsPerTile, rows - first), inner: inner, columns: columns)
          }
          if rows * inner * columns >= parallelWork && groups > 1 {
            DispatchQueue.concurrentPerform(iterations: groups, execute: body)
          } else {
            for group in 0..<groups { body(group) }
          }
        }
      }
    }
  }
  return result
}

/// Up to `rowsPerTile` rows of the product.
private func multiplyRows<T: BinaryFloatingPoint & SIMDScalar>(
  _ a: UnsafePointer<T>, _ b: UnsafePointer<T>, _ c: UnsafeMutablePointer<T>,
  rows: Int, inner: Int, columns: Int
) {
  var start = 0
  while start < inner {
    let end = min(start + innerBlock, inner)
    var column = 0
    if rows == rowsPerTile {
      while column + columnsPerTile <= columns {
        tile(a, b, c, column: column, from: start, to: end, inner: inner, columns: columns)
        column += columnsPerTile
      }
    }
    // Leftover rows and columns.
    for row in 0..<rows {
      for k in start..<end {
        let x = a[row * inner + k]
        for j in column..<columns { c[row * columns + j] += x * b[k * columns + j] }
      }
    }
    start = end
  }
}

@inline(__always)
private func tile<T: BinaryFloatingPoint & SIMDScalar>(
  _ a: UnsafePointer<T>, _ b: UnsafePointer<T>, _ c: UnsafeMutablePointer<T>,
  column: Int, from start: Int, to end: Int, inner: Int, columns: Int
) {
  func load(_ pointer: UnsafePointer<T>) -> SIMD8<T> {
    UnsafeRawPointer(pointer).loadUnaligned(as: SIMD8<T>.self)
  }
  func add(_ value: SIMD8<T>, to pointer: UnsafeMutablePointer<T>) {
    let sum = load(pointer) + value
    UnsafeMutableRawPointer(pointer).storeBytes(of: sum, as: SIMD8<T>.self)
  }
  var s00 = SIMD8<T>(), s01 = SIMD8<T>(), s10 = SIMD8<T>(), s11 = SIMD8<T>()
  var s20 = SIMD8<T>(), s21 = SIMD8<T>(), s30 = SIMD8<T>(), s31 = SIMD8<T>()
  for k in start..<end {
    let low = load(b + k * columns + column)
    let high = load(b + k * columns + column + 8)
    let x0 = a[k], x1 = a[inner + k], x2 = a[2 * inner + k], x3 = a[3 * inner + k]
    s00 += low * x0; s01 += high * x0
    s10 += low * x1; s11 += high * x1
    s20 += low * x2; s21 += high * x2
    s30 += low * x3; s31 += high * x3
  }
  let out = c + column
  add(s00, to: out); add(s01, to: out + 8)
  add(s10, to: out + columns); add(s11, to: out + columns + 8)
  add(s20, to: out + 2 * columns); add(s21, to: out + 2 * columns + 8)
  add(s30, to: out + 3 * columns); add(s31, to: out + 3 * columns + 8)
}
