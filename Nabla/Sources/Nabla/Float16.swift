import Darwin

// Swift's differentiation module covers Float and Double only, so we add Float16.
extension Float16: @retroactive Differentiable {
  public typealias TangentVector = Float16
  public mutating func move(by offset: Float16) { self += offset }
}

/// Half precision tensors. Sums and products are accumulated in `Float` and rounded once, so
/// that long reductions do not lose precision.
extension Float16: FloatingElement {
  public static func exponential(_ x: Float16) -> Float16 { Float16(Darwin.expf(Float(x))) }
  public static func logarithm(_ x: Float16) -> Float16 { Float16(Darwin.logf(Float(x))) }
  public static func hyperbolicTangent(_ x: Float16) -> Float16 { Float16(Darwin.tanhf(Float(x))) }
  public static func power(_ x: Float16, _ y: Float16) -> Float16 {
    Float16(Darwin.powf(Float(x), Float(y)))
  }

  public static func errorFunction(_ x: Float16) -> Float16 { Float16(Darwin.erff(Float(x))) }

  public static func total(_ values: [Float16]) -> Float16 {
    var result: Float = 0
    for value in values { result += Float(value) }
    return Float16(result)
  }

  public static func scatterAdd(_ values: [Float16], at offsets: [Int], count: Int) -> [Float16] {
    var result = [Float](repeating: 0, count: count)
    for i in 0..<offsets.count { result[offsets[i]] += Float(values[i]) }
    return result.map { Float16($0) }
  }

  public static func matrixProduct(
    _ left: [Float16], _ right: [Float16], batches: Int, rows: Int, inner: Int, columns: Int
  ) -> [Float16] {
    Float.matrixProduct(
      left.map { Float($0) }, right.map { Float($0) }, batches: batches, rows: rows, inner: inner,
      columns: columns
    ).map { Float16($0) }
  }
}

// Concrete conversions: a generic loop called from another module would be far slower.
private func halves(_ values: [Float]) -> [Float16] { values.map { Float16($0) } }
private func floats(_ values: [Float16]) -> [Float] { values.map { Float($0) } }

extension Tensor where Element: FloatingElement {
  /// The same values in another floating point type.
  @differentiable(reverse where Other: FloatingElement)
  public func cast<Other: FloatingElement>(to type: Other.Type) -> Tensor<Other> {
    if let same = self as? Tensor<Other> { return same }
    if let result = gpuConverted(to: type) { return result }
    let values = self.values
    let converted: [Other]
    // The types are tested first: casting an array checks every element, which is far slower
    // than converting it.
    if Element.self == Float.self && Other.self == Float16.self {
      converted = unsafeBitCast(halves(unsafeBitCast(values, to: [Float].self)), to: [Other].self)
    } else if Element.self == Float16.self && Other.self == Float.self {
      converted = unsafeBitCast(floats(unsafeBitCast(values, to: [Float16].self)), to: [Other].self)
    } else {
      converted = values.map { Other($0) }
    }
    return Tensor<Other>(shape: shape, values: converted)
  }

  @derivative(of: cast)
  @usableFromInline
  func vjpCast<Other: FloatingElement>(to type: Other.Type) -> (
    value: Tensor<Other>, pullback: (Tensor<Other>) -> Tensor
  ) {
    let shape = self.shape
    return (cast(to: type), { v in v.expanded(to: shape).cast(to: Element.self) })
  }
}
