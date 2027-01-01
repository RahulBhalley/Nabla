/// Multi-head self-attention over `[batch, tokens, dimensions]`.
@Model
public struct SelfAttention: Layer {
  public var queryKeyValue: Dense
  public var output: Dense
  @noDerivative public let heads: Int
  /// A causal layer lets each token see only itself and earlier tokens.
  @noDerivative public let causal: Bool
  /// Drops attention weights while training.
  @noDerivative public let dropout: Dropout

  public init(
    dimensions: Int, heads: Int, causal: Bool = false, dropout: Float = 0,
    using generator: inout SeededGenerator
  ) {
    precondition(
      heads > 0 && dimensions % heads == 0, "\(dimensions) dimensions do not split into \(heads) heads")
    queryKeyValue = Dense(inputs: dimensions, outputs: 3 * dimensions, using: &generator)
    output = Dense(inputs: dimensions, outputs: dimensions, using: &generator)
    self.heads = heads
    self.causal = causal
    // Draw a seed only when needed, so that models without dropout initialise as before.
    self.dropout = Dropout(rate: dropout, seed: dropout > 0 ? generator.next() : 0)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let shape = withoutDerivative(at: input.shape)
    precondition(shape.count == 3, "attention needs [batch, tokens, dimensions], got \(shape)")
    let (batch, tokens, dimensions) = (shape[0], shape[1], shape[2])
    let perHead = dimensions / heads

    let projected = queryKeyValue(input.reshaped(to: [batch * tokens, dimensions]), mode: mode)
      .reshaped(to: [batch, tokens, 3 * heads, perHead])
      .transposed([0, 2, 1, 3])
    // [batch, heads, tokens, perHead] each.
    let query = projected.slice(0..<heads, axis: 1)
    let key = projected.slice(heads..<2 * heads, axis: 1)
    let value = projected.slice(2 * heads..<3 * heads, axis: 1)

    let scale = Float(perHead).squareRoot()
    var scores = matmul(query, key.transposed([0, 1, 3, 2])) / scale
    if causal { scores = scores + withoutDerivative(at: futureMask(tokens)) }
    let mixed = matmul(dropout(scores.softmax(), mode: mode), value)
      .transposed([0, 2, 1, 3])
      .reshaped(to: [batch * tokens, dimensions])
    return output(mixed, mode: mode).reshaped(to: shape)
  }

  private func futureMask(_ tokens: Int) -> Tensor<Float> {
    var values = [Float](repeating: 0, count: tokens * tokens)
    for row in 0..<tokens {
      for column in (row + 1)..<tokens { values[row * tokens + column] = -1e9 }
    }
    return Tensor(shape: [tokens, tokens], values: values)
  }
}

/// A pre-norm transformer block: attention then a two layer network, each added to its input.
@Model
public struct TransformerBlock: Layer {
  public var attentionNorm: LayerNorm
  public var attention: SelfAttention
  public var feedForwardNorm: LayerNorm
  public var expand: Dense
  public var contract: Dense
  /// Drops outputs of the two layer network while training.
  @noDerivative public let dropout: Dropout

  public init(
    dimensions: Int, heads: Int, causal: Bool = false, dropout: Float = 0,
    using generator: inout SeededGenerator
  ) {
    attentionNorm = LayerNorm(dimensions: dimensions)
    attention = SelfAttention(
      dimensions: dimensions, heads: heads, causal: causal, dropout: dropout, using: &generator)
    feedForwardNorm = LayerNorm(dimensions: dimensions)
    expand = Dense(
      inputs: dimensions, outputs: 4 * dimensions, activation: .relu, using: &generator)
    contract = Dense(inputs: 4 * dimensions, outputs: dimensions, using: &generator)
    self.dropout = Dropout(rate: dropout, seed: dropout > 0 ? generator.next() : 0)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let shape = withoutDerivative(at: input.shape)
    let attended = input + attention(attentionNorm(input, mode: mode), mode: mode)
    let flat = feedForwardNorm(attended, mode: mode).reshaped(to: [shape[0] * shape[1], shape[2]])
    let changed = contract(expand(flat, mode: mode), mode: mode)
    return attended + dropout(changed, mode: mode).reshaped(to: shape)
  }
}
