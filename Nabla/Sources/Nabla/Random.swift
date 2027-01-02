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

  /// Draws positions along the last axis, each with probability proportional to its value:
  /// PyTorch's `multinomial`. `[..., classes]` gives `[..., samples]`. The values need not
  /// add up to 1. It runs on the CPU.
  public func multinomial(
    _ samples: Int = 1, replacement: Bool = true, using generator: inout SeededGenerator
  ) -> Tensor<Int32> {
    precondition(rank > 0 && shape[rank - 1] > 0, "multinomial needs [..., classes]")
    precondition(samples >= 0, "a negative number of samples")
    let classes = shape[rank - 1]
    let weights = values.map { Double($0) }
    var result = [Int32]()
    for start in stride(from: 0, to: weights.count, by: classes) {
      let row = weights[start..<start + classes]
      precondition(row.allSatisfy { $0 >= 0 && $0.isFinite }, "weights must be finite and not negative")
      var total = 0.0
      var sums = row.map { weight in
        total += weight
        return total
      }
      precondition(samples == 0 || total > 0, "the weights are all zero")
      precondition(
        replacement || row.filter { $0 > 0 }.count >= samples,
        "not enough positive weights to draw \(samples) without replacement")
      for _ in 0..<samples {
        let draw = Double.random(in: 0..<sums[classes - 1], using: &generator)
        // The first running total above the draw. A zero weight never raises the total.
        var (low, high) = (0, classes - 1)
        while low < high {
          let middle = (low + high) / 2
          if sums[middle] > draw { high = middle } else { low = middle + 1 }
        }
        result.append(Int32(low))
        if !replacement {
          // Recompute, not subtract, so that the drawn class gets exactly no share.
          var running = 0.0
          var previous = 0.0
          for k in 0..<classes {
            let weight = k == low ? 0 : sums[k] - previous
            previous = sums[k]
            running += weight
            sums[k] = running
          }
        }
      }
    }
    return Tensor<Int32>(shape: shape.dropLast() + [samples], values: result)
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
