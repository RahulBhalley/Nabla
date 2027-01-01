import Darwin

/// A small seeded generator (SplitMix64), so that runs can be repeated.
public struct SeededGenerator: RandomNumberGenerator, Sendable {
  private var state: UInt64

  public init(seed: UInt64) { state = seed }

  public mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
}

extension Tensor where Element: FloatingElement {
  /// Uniform values in `low ..< high`.
  public static func randomUniform(
    _ shape: [Int], low: Double = 0, high: Double = 1, using generator: inout SeededGenerator
  ) -> Tensor {
    var values = [Element]()
    for _ in 0..<elementCount(shape) {
      values.append(Element(Double.random(in: low..<high, using: &generator)))
    }
    return Tensor(shape: shape, values: values)
  }

  /// Normally distributed values (Box-Muller).
  public static func randomNormal(
    _ shape: [Int], mean: Double = 0, standardDeviation: Double = 1,
    using generator: inout SeededGenerator
  ) -> Tensor {
    var values = [Element]()
    for _ in 0..<elementCount(shape) {
      let u = Double.random(in: Double.leastNonzeroMagnitude..<1, using: &generator)
      let v = Double.random(in: 0..<1, using: &generator)
      let normal = (-2 * Darwin.log(u)).squareRoot() * Darwin.cos(2 * .pi * v)
      values.append(Element(mean + standardDeviation * normal))
    }
    return Tensor(shape: shape, values: values)
  }
}
