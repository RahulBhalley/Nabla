import os

/// Layers such as dropout behave differently while training.
public enum Mode: Sendable { case training, inference }

public protocol Layer: ParameterContainer {
  associatedtype Input: Differentiable
  associatedtype Output: Differentiable

  @differentiable(reverse)
  func callAsFunction(_ input: Input, mode: Mode) -> Output
}

/// `activation(input * weight + bias)` for `[batch, inputs]`.
@Model
public struct Dense: Layer {
  public var weight: Tensor<Float>
  public var bias: Tensor<Float>
  @noDerivative public let activation: Activation

  public init(
    inputs: Int, outputs: Int, activation: Activation = .identity,
    using generator: inout SeededGenerator
  ) {
    // Glorot uniform.
    let limit = (6 / Double(inputs + outputs)).squareRoot()
    weight = .randomUniform([inputs, outputs], low: -limit, high: limit, using: &generator)
    bias = .zeros([outputs])
    self.activation = activation
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    activation(matmul(input, weight) + bias)
  }
}

/// Maps ids to rows of a table. Not a `Layer`: its input cannot be differentiated.
@Model
public struct Embedding {
  public var table: Tensor<Float>

  public init(vocabulary: Int, dimensions: Int, using generator: inout SeededGenerator) {
    table = .randomNormal([vocabulary, dimensions], standardDeviation: 0.02, using: &generator)
  }

  /// `ids` of shape `s` give a result of shape `s + [dimensions]`.
  @differentiable(reverse)
  public func callAsFunction(_ ids: Tensor<Int32>) -> Tensor<Float> {
    let shape = withoutDerivative(at: ids.shape + [table.shape[1]])
    return table.rows(ids.values).reshaped(to: shape)
  }
}

/// A seeded random source that a layer can share between calls.
public final class RandomSource: Sendable {
  private let generator: OSAllocatedUnfairLock<SeededGenerator>

  public init(seed: UInt64) {
    generator = OSAllocatedUnfairLock(initialState: SeededGenerator(seed: seed))
  }

  /// A fresh key for `dropoutMask`.
  func key() -> UInt64 { generator.withLock { $0.next() } }

  func uniform(_ shape: [Int]) -> Tensor<Float> {
    generator.withLock { .randomUniform(shape, using: &$0) }
  }
}

/// Zeroes a fraction of its input while training and scales up the rest.
@Model
public struct Dropout: Layer {
  @noDerivative public let rate: Float
  @noDerivative public let random: RandomSource

  public init(rate: Float, seed: UInt64 = 0) {
    precondition(rate >= 0 && rate < 1, "dropout rate \(rate) must be in 0..<1")
    self.rate = rate
    random = RandomSource(seed: seed)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    if mode == .inference || rate == 0 { return input }
    return input * withoutDerivative(at: mask(input.shape))
  }

  private func mask(_ shape: [Int]) -> Tensor<Float> {
    Tensor.dropoutMask(shape, rate: rate, key: random.key())
  }
}

extension Tensor where Element: FloatingElement {
  /// Zero mean and unit variance along the last axis.
  @differentiable(reverse)
  public func normalizedLastAxis(epsilon: Element) -> Tensor {
    let centered = self - mean(axes: [-1], keepDimensions: true)
    let variance = (centered * centered).mean(axes: [-1], keepDimensions: true)
    let shape = withoutDerivative(at: variance.shape)
    let floor = withoutDerivative(at: Tensor.full(shape, epsilon))
    return centered / (variance + floor).sqrt()
  }
}

@Model
public struct LayerNorm: Layer {
  public var scale: Tensor<Float>
  public var offset: Tensor<Float>
  @noDerivative public let epsilon: Float

  public init(dimensions: Int, epsilon: Float = 1e-5) {
    scale = .ones([dimensions])
    offset = .zeros([dimensions])
    self.epsilon = epsilon
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    input.normalizedLastAxis(epsilon: epsilon) * scale + offset
  }
}

/// Two layers in a row. Nest it for longer chains, or write a `@Model` struct.
@Model
public struct Sequential<First: Layer, Second: Layer>: Layer
where First.Output == Second.Input {
  public var first: First
  public var second: Second

  public init(_ first: First, _ second: Second) {
    self.first = first
    self.second = second
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: First.Input, mode: Mode = .inference) -> Second.Output {
    second(first(input, mode: mode), mode: mode)
  }
}

extension Tensor where Element == Float {
  /// Zero with probability `rate`, otherwise `1 / (1 - rate)`. The same key gives the same
  /// mask on the CPU and the GPU.
  static func dropoutMask(_ shape: [Int], rate: Float, key: UInt64) -> Tensor {
    if let result = gpuDropoutMask(shape, rate: rate, key: key) { return result }
    let (low, high) = (UInt32(truncatingIfNeeded: key), UInt32(truncatingIfNeeded: key >> 32))
    let scale = 1 / (1 - rate)
    let values = [Float](unsafeUninitializedCapacity: elementCount(shape)) { buffer, count in
      count = elementCount(shape)
      for i in 0..<count {
        // Two rounds of MurmurHash3's finaliser, one for each half of the key.
        var x = UInt32(truncatingIfNeeded: i) &+ low
        for round in 0..<2 {
          if round == 1 { x ^= high }
          x ^= x >> 16
          x &*= 0x85EB_CA6B
          x ^= x >> 13
          x &*= 0xC2B2_AE35
          x ^= x >> 16
        }
        buffer[i] = Float(x >> 8) * 0x1p-24 < rate ? 0 : scale
      }
    }
    return Tensor(shape: shape, values: values)
  }
}
