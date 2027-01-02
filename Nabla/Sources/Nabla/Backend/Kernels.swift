// Elementwise and reduction kernels. They are protocol requirements so that each element
// type gets a compiled copy here: a generic loop called from another module runs about a
// hundred times slower.

public enum UnaryOperation<Element: Sendable>: Sendable {
  case negate, exp, log, sqrt, tanh, relu, sigmoid
  case multiply(Element), divide(Element), power(Element)
  // Local slopes used by derivative rules.
  case reciprocal, halfReciprocal, oneMinusSquare, isPositive, sigmoidSlope
  case powerSlope(Element)
  case abs, sign, erf, softplus
}

public enum BinaryOperation: Sendable {
  case add, subtract, multiply, divide, equal
  /// `maximum` keeps NaN; `greaterOrEqual` gives 1 or 0.
  case maximum, greaterOrEqual
}

extension FloatingElement {
  public static func apply(_ operation: UnaryOperation<Self>, to x: [Self]) -> [Self] {
    // The switch is outside the loops so that each loop stays simple.
    func each(_ transform: (Self) -> Self) -> [Self] {
      [Self](unsafeUninitializedCapacity: x.count) { result, count in
        for i in 0..<x.count { result.initializeElement(at: i, to: transform(x[i])) }
        count = x.count
      }
    }
    switch operation {
    case .negate: return each { -$0 }
    case .exp: return each(exponential)
    case .log: return each(logarithm)
    case .sqrt: return each { $0.squareRoot() }
    case .tanh: return each(hyperbolicTangent)
    case .relu: return each { $0 > 0 ? $0 : 0 }
    case .sigmoid: return each { 1 / (1 + exponential(-$0)) }
    case .multiply(let y): return each { $0 * y }
    case .divide(let y): return each { $0 / y }
    case .power(let p): return each { power($0, p) }
    case .reciprocal: return each { 1 / $0 }
    case .halfReciprocal: return each { 1 / (2 * $0) }
    case .oneMinusSquare: return each { 1 - $0 * $0 }
    case .isPositive: return each { $0 > 0 ? 1 : 0 }
    case .sigmoidSlope: return each { $0 * (1 - $0) }
    case .powerSlope(let p): return each { p * power($0, p - 1) }
    case .abs: return each { Swift.abs($0) }
    case .sign: return each { $0 > 0 ? 1 : ($0 < 0 ? -1 : 0) }
    case .erf: return each(errorFunction)
    case .softplus:
      return each { $0 > 0 ? $0 + logarithm(1 + exponential(-$0)) : logarithm(1 + exponential($0)) }
    }
  }

  /// `a` and `b` have the same length.
  public static func combine(_ a: [Self], _ b: [Self], _ operation: BinaryOperation) -> [Self] {
    precondition(a.count == b.count)
    func each(_ body: (Self, Self) -> Self) -> [Self] {
      [Self](unsafeUninitializedCapacity: a.count) { result, count in
        for i in 0..<a.count { result.initializeElement(at: i, to: body(a[i], b[i])) }
        count = a.count
      }
    }
    switch operation {
    case .add: return each { $0 + $1 }
    case .subtract: return each { $0 - $1 }
    case .multiply: return each { $0 * $1 }
    case .divide: return each { $0 / $1 }
    case .equal: return each { $0 == $1 ? 1 : 0 }
    case .maximum: return each { $0.isNaN || $0 >= $1 ? $0 : $1 }
    case .greaterOrEqual: return each { $0 >= $1 ? 1 : 0 }
    }
  }

  /// `values[offsets[0]], values[offsets[1]], ...`
  /// A negative offset reads as zero.
  public static func gather(_ values: [Self], at offsets: [Int]) -> [Self] {
    offsets.map { $0 < 0 ? 0 : values[$0] }
  }

  /// Adds each value into position `offsets[i]` of `count` zeros, skipping negative offsets.
  public static func scatterAdd(_ values: [Self], at offsets: [Int], count: Int) -> [Self] {
    var result = [Self](repeating: 0, count: count)
    for i in 0..<offsets.count where offsets[i] >= 0 { result[offsets[i]] += values[i] }
    return result
  }

  public static func total(_ values: [Self]) -> Self {
    var result: Self = 0
    for value in values { result += value }
    return result
  }

  /// The largest of `size` values spaced `inner` apart, for each of `outer * inner` lines.
  /// NaN wins, so that it is not silently dropped.
  public static func maximum(_ values: [Self], outer: Int, size: Int, inner: Int) -> [Self] {
    var result = [Self]()
    result.reserveCapacity(outer * inner)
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
    return result
  }
}
