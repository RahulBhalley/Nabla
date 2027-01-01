// torch.nn's multi-head attention and transformer layers.

/// An additive mask that lets each token see only itself and earlier ones.
public func causalMask(_ tokens: Int) -> Tensor<Float> {
  var values = [Float](repeating: 0, count: tokens * tokens)
  for row in 0..<tokens {
    for column in (row + 1)..<tokens { values[row * tokens + column] = -.infinity }
  }
  return Tensor(shape: [tokens, tokens], values: values)
}

/// Attention from `query` over `key` and `value`, all `[batch, tokens, ...]`.
///
/// `mask` is `[query tokens, key tokens]` and is added to the scores: 0 allows, -infinity
/// forbids. `padding` is `[batch, key tokens]` with 1 for tokens to ignore. A query that may
/// attend to nothing gets NaN, as in PyTorch.
@Model
public struct MultiheadAttention {
  public var query: Dense
  public var key: Dense
  public var value: Dense
  public var output: Dense
  @noDerivative public let heads: Int
  @noDerivative public let dropout: Dropout

  public init(
    dimensions: Int, heads: Int, keyDimensions: Int? = nil, valueDimensions: Int? = nil,
    dropout: Float = 0, using generator: inout SeededGenerator
  ) {
    precondition(
      heads > 0 && dimensions % heads == 0,
      "\(dimensions) dimensions do not split into \(heads) heads")
    query = Dense(inputs: dimensions, outputs: dimensions, using: &generator)
    key = Dense(inputs: keyDimensions ?? dimensions, outputs: dimensions, using: &generator)
    value = Dense(inputs: valueDimensions ?? dimensions, outputs: dimensions, using: &generator)
    output = Dense(inputs: dimensions, outputs: dimensions, using: &generator)
    self.heads = heads
    self.dropout = Dropout(rate: dropout, seed: dropout > 0 ? generator.next() : 0)
  }

  @differentiable(reverse, wrt: (self, queries, keys, values))
  public func callAsFunction(
    _ queries: Tensor<Float>, _ keys: Tensor<Float>, _ values: Tensor<Float>,
    mask: Tensor<Float>? = nil, padding: Tensor<Float>? = nil, mode: Mode = .inference
  ) -> Tensor<Float> {
    let q = split(query, queries)
    let k = split(key, keys)
    let v = split(value, values)
    var scores = matmul(q, k.transposed([0, 1, 3, 2]))
      / withoutDerivative(at: Float(q.shape[3]).squareRoot())
    let added = withoutDerivative(at: additive(queries, keys, mask, padding))
    scores = scores + added
    let mixed = matmul(dropout(scores.softmax(), mode: mode), v).transposed([0, 2, 1, 3])
    let shape = withoutDerivative(at: queries.shape)
    let joined = mixed.reshaped(
      to: withoutDerivative(at: [shape[0] * shape[1], output.weight.shape[0]]))
    return output(joined, mode: mode).reshaped(
      to: withoutDerivative(at: [shape[0], shape[1], output.weight.shape[1]]))
  }

  /// `[batch, heads, query tokens, key tokens]`, the share each query gives each key.
  public func weights(
    _ queries: Tensor<Float>, _ keys: Tensor<Float>, mask: Tensor<Float>? = nil,
    padding: Tensor<Float>? = nil
  ) -> Tensor<Float> {
    let q = split(query, queries)
    let k = split(key, keys)
    let scores = matmul(q, k.transposed([0, 1, 3, 2])) / Float(q.shape[3]).squareRoot()
    return (scores + additive(queries, keys, mask, padding)).softmax()
  }

  /// `[batch, heads, tokens, dimensions per head]`.
  @differentiable(reverse, wrt: (self, projection, input))
  private func split(_ projection: Dense, _ input: Tensor<Float>) -> Tensor<Float> {
    let shape = withoutDerivative(at: input.shape)
    precondition(shape.count == 3, "attention needs [batch, tokens, dimensions], got \(shape)")
    let size = withoutDerivative(at: projection.weight.shape[1])
    return projection(input.reshaped(to: [shape[0] * shape[1], shape[2]]))
      .reshaped(to: withoutDerivative(at: [shape[0], shape[1], heads, size / heads]))
      .transposed([0, 2, 1, 3])
  }

  private func additive(
    _ queryInput: Tensor<Float>, _ keyInput: Tensor<Float>, _ mask: Tensor<Float>?,
    _ padding: Tensor<Float>?
  ) -> Tensor<Float> {
    let (batch, queries, keys) = (queryInput.shape[0], queryInput.shape[1], keyInput.shape[1])
    let allowed = mask?.values
    let ignored = padding?.values
    precondition(mask == nil || mask!.shape == [queries, keys], "the mask must be [queries, keys]")
    precondition(padding == nil || padding!.shape == [batch, keys], "padding must be [batch, keys]")
    var result = [Float](repeating: 0, count: batch * queries * keys)
    for b in 0..<batch {
      for q in 0..<queries {
        for k in 0..<keys {
          var value = allowed?[q * keys + k] ?? 0
          if let ignored, ignored[b * keys + k] != 0 { value = -.infinity }
          result[(b * queries + q) * keys + k] = value
        }
      }
    }
    return Tensor(shape: [batch, 1, queries, keys], values: result)
  }
}

/// The two layer network in transformer layers.
@Model
public struct FeedForward: Layer {
  public var expand: Dense
  public var contract: Dense
  @noDerivative public let dropout: Dropout

  public init(
    dimensions: Int, hidden: Int, activation: Activation = .relu, dropout: Float = 0,
    using generator: inout SeededGenerator
  ) {
    expand = Dense(inputs: dimensions, outputs: hidden, activation: activation, using: &generator)
    contract = Dense(inputs: hidden, outputs: dimensions, using: &generator)
    self.dropout = Dropout(rate: dropout, seed: dropout > 0 ? generator.next() : 0)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let shape = withoutDerivative(at: input.shape)
    let flat = input.reshaped(
      to: withoutDerivative(at: [input.count / shape[shape.count - 1], shape[shape.count - 1]]))
    return contract(dropout(expand(flat, mode: mode), mode: mode), mode: mode).reshaped(to: shape)
  }
}

/// Self-attention then a feed-forward network, each added to its input and normalized:
/// after the sum, as in PyTorch's default, or before the sublayer with `normalizeFirst`.
@Model
public struct TransformerEncoderLayer {
  public var attention: MultiheadAttention
  public var feedForward: FeedForward
  public var attentionNorm: LayerNorm
  public var feedForwardNorm: LayerNorm
  @noDerivative public let normalizeFirst: Bool
  @noDerivative public let dropout: Dropout

  public init(
    dimensions: Int, heads: Int, feedForward hidden: Int? = nil, activation: Activation = .relu,
    dropout: Float = 0, normalizeFirst: Bool = false, using generator: inout SeededGenerator
  ) {
    attention = MultiheadAttention(
      dimensions: dimensions, heads: heads, dropout: dropout, using: &generator)
    feedForward = FeedForward(
      dimensions: dimensions, hidden: hidden ?? 4 * dimensions, activation: activation,
      dropout: dropout, using: &generator)
    attentionNorm = LayerNorm(dimensions: dimensions)
    feedForwardNorm = LayerNorm(dimensions: dimensions)
    self.normalizeFirst = normalizeFirst
    self.dropout = Dropout(rate: dropout, seed: dropout > 0 ? generator.next() : 0)
  }

  @differentiable(reverse, wrt: (self, input))
  public func callAsFunction(
    _ input: Tensor<Float>, mask: Tensor<Float>? = nil, padding: Tensor<Float>? = nil,
    mode: Mode = .inference
  ) -> Tensor<Float> {
    let before = withoutDerivative(at: normalizeFirst)
    let first = before ? attentionNorm(input, mode: mode) : input
    var value = input + dropout(
      attention(first, first, first, mask: mask, padding: padding, mode: mode), mode: mode)
    if !before { value = attentionNorm(value, mode: mode) }
    let second = before ? feedForwardNorm(value, mode: mode) : value
    var result = value + dropout(feedForward(second, mode: mode), mode: mode)
    if !before { result = feedForwardNorm(result, mode: mode) }
    return result
  }
}

/// Self-attention, attention over the encoder's `memory`, then a feed-forward network.
@Model
public struct TransformerDecoderLayer {
  public var attention: MultiheadAttention
  public var memoryAttention: MultiheadAttention
  public var feedForward: FeedForward
  public var attentionNorm: LayerNorm
  public var memoryNorm: LayerNorm
  public var feedForwardNorm: LayerNorm
  @noDerivative public let normalizeFirst: Bool
  @noDerivative public let dropout: Dropout

  public init(
    dimensions: Int, heads: Int, feedForward hidden: Int? = nil, activation: Activation = .relu,
    dropout: Float = 0, normalizeFirst: Bool = false, using generator: inout SeededGenerator
  ) {
    attention = MultiheadAttention(
      dimensions: dimensions, heads: heads, dropout: dropout, using: &generator)
    memoryAttention = MultiheadAttention(
      dimensions: dimensions, heads: heads, dropout: dropout, using: &generator)
    feedForward = FeedForward(
      dimensions: dimensions, hidden: hidden ?? 4 * dimensions, activation: activation,
      dropout: dropout, using: &generator)
    attentionNorm = LayerNorm(dimensions: dimensions)
    memoryNorm = LayerNorm(dimensions: dimensions)
    feedForwardNorm = LayerNorm(dimensions: dimensions)
    self.normalizeFirst = normalizeFirst
    self.dropout = Dropout(rate: dropout, seed: dropout > 0 ? generator.next() : 0)
  }

  @differentiable(reverse, wrt: (self, input, memory))
  public func callAsFunction(
    _ input: Tensor<Float>, memory: Tensor<Float>, mask: Tensor<Float>? = nil,
    memoryMask: Tensor<Float>? = nil, padding: Tensor<Float>? = nil,
    memoryPadding: Tensor<Float>? = nil, mode: Mode = .inference
  ) -> Tensor<Float> {
    let before = withoutDerivative(at: normalizeFirst)
    let first = before ? attentionNorm(input, mode: mode) : input
    var value = input + dropout(
      attention(first, first, first, mask: mask, padding: padding, mode: mode), mode: mode)
    if !before { value = attentionNorm(value, mode: mode) }
    let second = before ? memoryNorm(value, mode: mode) : value
    var attended = value + dropout(
      memoryAttention(
        second, memory, memory, mask: memoryMask, padding: memoryPadding, mode: mode), mode: mode)
    if !before { attended = memoryNorm(attended, mode: mode) }
    let third = before ? feedForwardNorm(attended, mode: mode) : attended
    var result = attended + dropout(feedForward(third, mode: mode), mode: mode)
    if !before { result = feedForwardNorm(result, mode: mode) }
    return result
  }
}

/// Encoder layers in a row, with an optional normalization at the end.
@Model
public struct TransformerEncoder {
  public var layers: [TransformerEncoderLayer]
  public var norm: LayerNorm
  @noDerivative public let normalizesOutput: Bool

  public init(
    layers count: Int, dimensions: Int, heads: Int, feedForward: Int? = nil,
    activation: Activation = .relu, dropout: Float = 0, normalizeFirst: Bool = false,
    normalizesOutput: Bool = false, using generator: inout SeededGenerator
  ) {
    layers = (0..<count).map { _ in
      TransformerEncoderLayer(
        dimensions: dimensions, heads: heads, feedForward: feedForward, activation: activation,
        dropout: dropout, normalizeFirst: normalizeFirst, using: &generator)
    }
    norm = LayerNorm(dimensions: dimensions)
    self.normalizesOutput = normalizesOutput
  }

  @differentiable(reverse, wrt: (self, input))
  public func callAsFunction(
    _ input: Tensor<Float>, mask: Tensor<Float>? = nil, padding: Tensor<Float>? = nil,
    mode: Mode = .inference
  ) -> Tensor<Float> {
    var value = input
    for index in 0..<withoutDerivative(at: layers.count) {
      value = layers[index](value, mask: mask, padding: padding, mode: mode)
    }
    if withoutDerivative(at: normalizesOutput) { value = norm(value, mode: mode) }
    return value
  }
}

/// Decoder layers in a row, all reading the same memory.
@Model
public struct TransformerDecoder {
  public var layers: [TransformerDecoderLayer]
  public var norm: LayerNorm
  @noDerivative public let normalizesOutput: Bool

  public init(
    layers count: Int, dimensions: Int, heads: Int, feedForward: Int? = nil,
    activation: Activation = .relu, dropout: Float = 0, normalizeFirst: Bool = false,
    normalizesOutput: Bool = false, using generator: inout SeededGenerator
  ) {
    layers = (0..<count).map { _ in
      TransformerDecoderLayer(
        dimensions: dimensions, heads: heads, feedForward: feedForward, activation: activation,
        dropout: dropout, normalizeFirst: normalizeFirst, using: &generator)
    }
    norm = LayerNorm(dimensions: dimensions)
    self.normalizesOutput = normalizesOutput
  }

  @differentiable(reverse, wrt: (self, input, memory))
  public func callAsFunction(
    _ input: Tensor<Float>, memory: Tensor<Float>, mask: Tensor<Float>? = nil,
    memoryMask: Tensor<Float>? = nil, padding: Tensor<Float>? = nil,
    memoryPadding: Tensor<Float>? = nil, mode: Mode = .inference
  ) -> Tensor<Float> {
    var value = input
    for index in 0..<withoutDerivative(at: layers.count) {
      value = layers[index](
        value, memory: memory, mask: mask, memoryMask: memoryMask, padding: padding,
        memoryPadding: memoryPadding, mode: mode)
    }
    if withoutDerivative(at: normalizesOutput) { value = norm(value, mode: mode) }
    return value
  }
}

/// An encoder over `source` and a decoder over `target`, both `[batch, tokens, dimensions]`.
/// The caller embeds tokens and adds positions.
@Model
public struct Transformer {
  public var encoder: TransformerEncoder
  public var decoder: TransformerDecoder

  public init(
    dimensions: Int = 512, heads: Int = 8, encoderLayers: Int = 6, decoderLayers: Int = 6,
    feedForward: Int = 2048, activation: Activation = .relu, dropout: Float = 0.1,
    normalizeFirst: Bool = false, using generator: inout SeededGenerator
  ) {
    encoder = TransformerEncoder(
      layers: encoderLayers, dimensions: dimensions, heads: heads, feedForward: feedForward,
      activation: activation, dropout: dropout, normalizeFirst: normalizeFirst,
      normalizesOutput: true, using: &generator)
    decoder = TransformerDecoder(
      layers: decoderLayers, dimensions: dimensions, heads: heads, feedForward: feedForward,
      activation: activation, dropout: dropout, normalizeFirst: normalizeFirst,
      normalizesOutput: true, using: &generator)
  }

  /// `targetMask` is usually `causalMask(target tokens)`.
  @differentiable(reverse, wrt: (self, source, target))
  public func callAsFunction(
    _ source: Tensor<Float>, _ target: Tensor<Float>, sourceMask: Tensor<Float>? = nil,
    targetMask: Tensor<Float>? = nil, sourcePadding: Tensor<Float>? = nil,
    targetPadding: Tensor<Float>? = nil, mode: Mode = .inference
  ) -> Tensor<Float> {
    let memory = encoder(source, mask: sourceMask, padding: sourcePadding, mode: mode)
    return decoder(
      target, memory: memory, mask: targetMask, padding: targetPadding,
      memoryPadding: sourcePadding, mode: mode)
  }
}
