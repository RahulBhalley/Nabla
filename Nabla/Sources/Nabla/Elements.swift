import Darwin

/// A type a tensor can hold.
public protocol TensorElement: BitwiseCopyable, Sendable, Equatable {
  static var zeroValue: Self { get }
}

/// A floating point element, which tensors can differentiate.
public protocol FloatingElement: TensorElement, BinaryFloatingPoint, Differentiable
where TangentVector == Self, RawSignificand: FixedWidthInteger {
  static func exponential(_ x: Self) -> Self
  static func logarithm(_ x: Self) -> Self
  static func hyperbolicTangent(_ x: Self) -> Self
  static func power(_ x: Self, _ y: Self) -> Self
  static func errorFunction(_ x: Self) -> Self
  /// Batched row-major matrix product on the best device for this type.
  static func apply(_ operation: UnaryOperation<Self>, to x: [Self]) -> [Self]
  static func combine(_ a: [Self], _ b: [Self], _ operation: BinaryOperation) -> [Self]
  static func gather(_ values: [Self], at offsets: [Int]) -> [Self]
  static func scatterAdd(_ values: [Self], at offsets: [Int], count: Int) -> [Self]
  static func total(_ values: [Self]) -> Self
  static func maximum(_ values: [Self], outer: Int, size: Int, inner: Int) -> [Self]
  static func matrixProduct(
    _ left: [Self], _ right: [Self], batches: Int, rows: Int, inner: Int, columns: Int
  ) -> [Self]
}

extension FloatingElement {
  public static var zeroValue: Self { 0 }
}

extension Float: FloatingElement {
  public static func exponential(_ x: Float) -> Float { Darwin.expf(x) }
  public static func logarithm(_ x: Float) -> Float { Darwin.logf(x) }
  public static func hyperbolicTangent(_ x: Float) -> Float { Darwin.tanhf(x) }
  public static func power(_ x: Float, _ y: Float) -> Float { Darwin.powf(x, y) }
  public static func errorFunction(_ x: Float) -> Float { Darwin.erff(x) }
}

extension Double: FloatingElement {
  public static func exponential(_ x: Double) -> Double { Darwin.exp(x) }
  public static func logarithm(_ x: Double) -> Double { Darwin.log(x) }
  public static func hyperbolicTangent(_ x: Double) -> Double { Darwin.tanh(x) }
  public static func power(_ x: Double, _ y: Double) -> Double { Darwin.pow(x, y) }
  public static func errorFunction(_ x: Double) -> Double { Darwin.erf(x) }
}

extension Int32: TensorElement { public static var zeroValue: Int32 { 0 } }
extension Bool: TensorElement { public static var zeroValue: Bool { false } }
