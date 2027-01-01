// torch.nn's dropout variants, linear layers, embedding bag and containers.

// MARK: - Dropout

/// Drops whole channels (the last axis) of each example. This one layer is PyTorch's
/// `Dropout1d`, `Dropout2d` and `Dropout3d`.
@Model
public struct ChannelDropout: Layer {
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
    precondition(shape.count >= 2, "channel dropout needs [batch, ..., channels], got \(shape)")
    var kept = [Int](repeating: 1, count: shape.count)
    kept[0] = shape[0]
    kept[shape.count - 1] = shape[shape.count - 1]
    return Tensor(
      shape: kept, values: random.uniform(kept).values.map { $0 < rate ? 0 : 1 / (1 - rate) })
  }
}

/// Dropout for SELU networks: dropped values take SELU's negative limit, and the result is
/// rescaled to keep the mean and variance. With `wholeChannels` it is PyTorch's
/// `FeatureAlphaDropout`.
@Model
public struct AlphaDropout: Layer {
  @noDerivative public let rate: Float
  @noDerivative public let wholeChannels: Bool
  @noDerivative public let random: RandomSource

  public init(rate: Float, wholeChannels: Bool = false, seed: UInt64 = 0) {
    precondition(rate >= 0 && rate < 1, "dropout rate \(rate) must be in 0..<1")
    self.rate = rate
    self.wholeChannels = wholeChannels
    random = RandomSource(seed: seed)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    if mode == .inference || rate == 0 { return input }
    let (scale, shift) = withoutDerivative(at: parts(input.shape))
    return input * scale + shift
  }

  private func parts(_ shape: [Int]) -> (Tensor<Float>, Tensor<Float>) {
    let limit: Float = -1.7580993408473766
    let keep = 1 - rate
    let a = 1 / (keep * (1 + rate * limit * limit)).squareRoot()
    let b = -a * limit * rate
    var drawn = shape
    if wholeChannels {
      precondition(shape.count >= 2, "need [batch, ..., channels], got \(shape)")
      drawn = [Int](repeating: 1, count: shape.count)
      drawn[0] = shape[0]
      drawn[shape.count - 1] = shape[shape.count - 1]
    }
    let kept = random.uniform(drawn).values.map { $0 < rate ? false : true }
    return (
      Tensor(shape: drawn, values: kept.map { $0 ? a : 0 }),
      Tensor(shape: drawn, values: kept.map { $0 ? b : a * limit + b }))
  }
}

// MARK: - Linear

/// Returns its input.
@Model
public struct Identity: Layer {
  public init() {}

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    input
  }
}

/// `x1' W[k] x2 + bias[k]` for each output `k`. Takes `[batch, n]` and `[batch, m]`.
@Model
public struct Bilinear {
  /// `[n, outputs, m]`.
  public var weight: Tensor<Float>
  public var bias: Tensor<Float>

  public init(first: Int, second: Int, outputs: Int, using generator: inout SeededGenerator) {
    let limit = 1 / Double(first).squareRoot()
    weight = .randomUniform([first, outputs, second], low: -limit, high: limit, using: &generator)
    bias = .zeros([outputs])
  }

  @differentiable(reverse)
  public func callAsFunction(_ first: Tensor<Float>, _ second: Tensor<Float>) -> Tensor<Float> {
    let sizes = withoutDerivative(at: weight.shape)
    let (n, outputs, m) = (sizes[0], sizes[1], sizes[2])
    let batch = withoutDerivative(at: first.shape[0])
    precondition(
      first.shape == [batch, n] && second.shape == [batch, m],
      "bilinear needs [batch, \(n)] and [batch, \(m)]")
    // [batch, outputs * m], then weighted by the second input.
    let projected = matmul(first, weight.reshaped(to: [n, outputs * m]))
      .reshaped(to: [batch, outputs, m])
    return matmul(projected, second.reshaped(to: [batch, m, 1])).reshaped(to: [batch, outputs])
      + bias
  }
}

// MARK: - Embedding bag

/// The sum, mean or largest of the embeddings of each row of ids.
@Model
public struct EmbeddingBag {
  public enum Pooling: Sendable { case sum, mean, max }

  public var table: Tensor<Float>
  @noDerivative public let pooling: Pooling

  public init(
    vocabulary: Int, dimensions: Int, pooling: Pooling = .mean,
    using generator: inout SeededGenerator
  ) {
    table = .randomNormal([vocabulary, dimensions], standardDeviation: 0.02, using: &generator)
    self.pooling = pooling
  }

  /// `ids` is `[bags, length]`; the result is `[bags, dimensions]`.
  @differentiable(reverse)
  public func callAsFunction(_ ids: Tensor<Int32>) -> Tensor<Float> {
    let shape = withoutDerivative(at: ids.shape)
    precondition(shape.count == 2 && shape[1] > 0, "ids must be [bags, length], got \(shape)")
    let rows = table.rows(ids.values)
      .reshaped(to: withoutDerivative(at: [shape[0], shape[1], table.shape[1]]))
    switch pooling {
    case .sum: return rows.sum(axes: [1])
    case .mean: return rows.mean(axes: [1])
    case .max: return rows.max(axis: 1)
    }
  }
}

// MARK: - Shapes

extension Tensor where Element: FloatingElement {
  /// Joins the axes from `start` to `end`, both included, into one.
  @differentiable(reverse)
  public func flattened(from start: Int = 1, to end: Int = -1) -> Tensor {
    let shape = withoutDerivative(at: flatShape(start, end))
    return reshaped(to: shape)
  }

  private func flatShape(_ start: Int, _ end: Int) -> [Int] {
    let (first, last) = (normalized(axis: start), normalized(axis: end))
    precondition(first <= last, "flatten from \(start) to \(end) is backwards")
    return Array(shape[..<first]) + [elementCount(Array(shape[first...last]))]
      + Array(shape[(last + 1)...])
  }

  /// Splits one axis into several.
  @differentiable(reverse)
  public func unflattened(axis: Int, into sizes: [Int]) -> Tensor {
    let shape = withoutDerivative(at: splitShape(axis, sizes))
    return reshaped(to: shape)
  }

  private func splitShape(_ axis: Int, _ sizes: [Int]) -> [Int] {
    let axis = normalized(axis: axis)
    precondition(
      elementCount(sizes) == shape[axis], "\(sizes) does not make up axis \(axis) of \(shape)")
    return Array(shape[..<axis]) + sizes + Array(shape[(axis + 1)...])
  }
}

/// `x.flattened(from:to:)` as a layer.
@Model
public struct Flatten: Layer {
  @noDerivative public let start: Int
  @noDerivative public let end: Int

  public init(from start: Int = 1, to end: Int = -1) {
    self.start = start
    self.end = end
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    input.flattened(from: start, to: end)
  }
}

/// `x.unflattened(axis:into:)` as a layer.
@Model
public struct Unflatten: Layer {
  @noDerivative public let axis: Int
  @noDerivative public let sizes: [Int]

  public init(axis: Int, into sizes: [Int]) {
    self.axis = axis
    self.sizes = sizes
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    input.unflattened(axis: axis, into: sizes)
  }
}

// MARK: - Containers

/// Any number of layers of one type, run one after another: PyTorch's `ModuleList` used as
/// a sequence. `Sequential` joins two layers of different types.
@Model
public struct LayerStack<Block: Layer>: Layer where Block.Input == Block.Output {
  public var layers: [Block]

  public init(_ layers: [Block]) { self.layers = layers }

  @differentiable(reverse)
  public func callAsFunction(_ input: Block.Input, mode: Mode = .inference) -> Block.Output {
    var value = input
    for index in 0..<withoutDerivative(at: layers.count) {
      value = layers[index](value, mode: mode)
    }
    return value
  }
}
