import Darwin
import _Differentiation

// The parts that published language models are built from. Weights may be stored as `Float16`,
// which halves a model's memory, while the values that pass through stay `Float`.

extension Tensor where Element == Float {
  /// `[..., inputs]` times a weight `[inputs, outputs]` stored in `Float` or `Float16`. The
  /// gradient reaches the input; the weight is taken as fixed.
  @differentiable(reverse, wrt: self)
  public func times<Weight: FloatingElement>(_ weight: Tensor<Weight>) -> Tensor {
    precondition(
      rank > 0 && weight.rank == 2 && shape[rank - 1] == weight.shape[0],
      "cannot multiply \(shape) by a weight of \(weight.shape)")
    let rows = count / Swift.max(weight.shape[0], 1)
    let flat = reshaped(to: [rows, weight.shape[0]])
    let result: Tensor
    if let full = weight as? Tensor<Float> {
      result = matmul(flat, full)
    } else if let half = weight as? Tensor<Float16> {
      result =
        Tensor.gpuMatmul(flat, halfWeights: half)
        ?? Tensor(
          shape: [rows, weight.shape[1]],
          values: halfWeightProduct(
            flat.values, half.values, rows: rows, inner: weight.shape[0], columns: weight.shape[1]))
    } else {
      result = matmul(flat, weight.cast(to: Float.self))
    }
    return result.reshaped(to: shape.dropLast() + [weight.shape[1]])
  }

  @derivative(of: times, wrt: self)
  @usableFromInline
  func vjpTimes<Weight: FloatingElement>(_ weight: Tensor<Weight>) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    (times(weight), { v in v.times(weight.matrixTransposed()) })
  }

  /// Rotary position embedding, as Llama in Hugging Face applies it: `[..., tokens, size]`,
  /// where the first token is at position `offset`.
  @differentiable(reverse, wrt: self)
  public func rotated(offset: Int = 0, base: Float = 10_000) -> Tensor {
    precondition(rank >= 2 && shape[rank - 1] % 2 == 0, "rotary positions need [..., tokens, even]")
    let tables = rotaryTables(
      tokens: shape[rank - 2], size: shape[rank - 1], offset: offset, base: base)
    return gpuRotated(cosine: tables.cosine, sine: tables.sine)
      ?? composedRotation(tables.cosine, tables.sine)
  }

  @derivative(of: rotated, wrt: self)
  @usableFromInline
  func vjpRotated(offset: Int, base: Float) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let tables = rotaryTables(
      tokens: shape[rank - 2], size: shape[rank - 1], offset: offset, base: base)
    return valueWithPullback(at: self) { $0.composedRotation(tables.cosine, tables.sine) }
  }

  @differentiable(reverse, wrt: self)
  func composedRotation(_ cosine: Tensor, _ sine: Tensor) -> Tensor {
    let axis = withoutDerivative(at: rank - 1)
    let size = withoutDerivative(at: shape[rank - 1])
    let first = slice(withoutDerivative(at: 0..<size / 2), axis: axis)
    let second = slice(withoutDerivative(at: size / 2..<size), axis: axis)
    let turned = (second * Tensor(-1)).concatenated(with: first, axis: axis)
    return self * withoutDerivative(at: cosine) + turned * withoutDerivative(at: sine)
  }

  /// `self` divided by the root mean square of its last axis, times `weights`: what
  /// `RMSNorm` computes.
  @differentiable(reverse, wrt: (self, weights))
  func rmsNormalized(_ weights: Tensor, epsilon: Float) -> Tensor {
    precondition(
      rank > 0 && weights.shape == [shape[rank - 1]], "\(weights.shape) does not fit \(shape)")
    return gpuRMSNormalized(weights, epsilon: epsilon)
      ?? composedRMS(weights, epsilon: epsilon)
  }

  @derivative(of: rmsNormalized, wrt: (self, weights))
  @usableFromInline
  func vjpRMSNormalized(_ weights: Tensor, epsilon: Float) -> (
    value: Tensor, pullback: (Tensor) -> (Tensor, Tensor)
  ) {
    valueWithPullback(at: self, weights) { $0.composedRMS($1, epsilon: epsilon) }
  }

  @differentiable(reverse, wrt: (self, weights))
  func composedRMS(_ weights: Tensor, epsilon: Float) -> Tensor {
    let square = (self * self).mean(axes: [-1], keepDimensions: true)
    return self / (square + withoutDerivative(at: Tensor(epsilon))).sqrt() * weights
  }
}

private func rotaryTables(
  tokens: Int, size: Int, offset: Int, base: Float
) -> (cosine: Tensor<Float>, sine: Tensor<Float>) {
  let half = size / 2
  let frequencies = (0..<half).map { 1 / powf(base, Float(2 * $0) / Float(size)) }
  var cosine = [Float](repeating: 0, count: tokens * size)
  var sine = cosine
  for token in 0..<tokens {
    for i in 0..<half {
      let angle = Float(offset + token) * frequencies[i]
      for column in [i, i + half] {
        cosine[token * size + column] = cosf(angle)
        sine[token * size + column] = sinf(angle)
      }
    }
  }
  return (Tensor(shape: [tokens, size], values: cosine), Tensor(shape: [tokens, size], values: sine))
}

/// `softmax(queries keys^T / sqrt(size)) values` for `queries [batch, heads, queries, size]`,
/// `keys [batch, keyHeads, keys, size]` and `values [batch, keyHeads, keys, valueSize]`.
///
/// `heads` may be a multiple of `keyHeads`, which is grouped-query attention: neighbouring
/// query heads share a key and value head. With `causal`, the last query may see every key, and
/// each earlier query one fewer, so that no token sees a later one.
@differentiable(reverse, wrt: (queries, keys, values))
public func scaledDotProductAttention(
  _ queries: Tensor<Float>, _ keys: Tensor<Float>, _ values: Tensor<Float>, causal: Bool = false
) -> Tensor<Float> {
  checkAttention(queries, keys, values, causal: causal)
  if let result = Tensor.gpuAttention(queries, keys, values, causal: causal) { return result }
  return composedAttention(queries, keys, values, causal: causal)
}

@derivative(of: scaledDotProductAttention, wrt: (queries, keys, values))
@usableFromInline
func vjpScaledDotProductAttention(
  _ queries: Tensor<Float>, _ keys: Tensor<Float>, _ values: Tensor<Float>, causal: Bool
) -> (
  value: Tensor<Float>,
  pullback: (Tensor<Float>) -> (Tensor<Float>, Tensor<Float>, Tensor<Float>)
) {
  checkAttention(queries, keys, values, causal: causal)
  return valueWithPullback(at: queries, keys, values) {
    composedAttention($0, $1, $2, causal: causal)
  }
}

private func checkAttention(
  _ queries: Tensor<Float>, _ keys: Tensor<Float>, _ values: Tensor<Float>, causal: Bool
) {
  let (q, k, v) = (queries.shape, keys.shape, values.shape)
  precondition(
    q.count == 4 && k.count == 4 && v.count == 4 && q[0] == k[0] && k[0] == v[0]
      && k[1] == v[1] && k[2] == v[2] && q[3] == k[3] && k[1] > 0 && q[1] % k[1] == 0 && k[2] > 0,
    "attention cannot combine queries \(q), keys \(k) and values \(v)")
  precondition(!causal || k[2] >= q[2], "causal attention needs a key for every query")
}

/// The same from ordinary operations, which is what the gradient and the CPU use.
@differentiable(reverse, wrt: (queries, keys, values))
func composedAttention(
  _ queries: Tensor<Float>, _ keys: Tensor<Float>, _ values: Tensor<Float>, causal: Bool
) -> Tensor<Float> {
  let heads = withoutDerivative(at: queries.shape[1])
  let size = withoutDerivative(at: queries.shape[3])
  let scores = matmul(queries, repeatedHeads(keys, to: heads).transposed([0, 1, 3, 2]))
    * withoutDerivative(at: Tensor(1 / Float(size).squareRoot()))
  let mask = withoutDerivative(
    at: causal ? laterTokens(queries: queries.shape[2], keys: keys.shape[2]) : Tensor(0))
  return matmul((scores + mask).softmax(), repeatedHeads(values, to: heads))
}

/// `[batch, groups, tokens, size]` with each group's head repeated to make `heads` heads.
@differentiable(reverse, wrt: x)
private func repeatedHeads(_ x: Tensor<Float>, to heads: Int) -> Tensor<Float> {
  let shape = withoutDerivative(at: x.shape)
  let copies = withoutDerivative(at: heads / shape[1])
  if copies == 1 { return x }
  return x.reshaped(to: withoutDerivative(at: [shape[0], shape[1], 1, shape[2], shape[3]]))
    .expanded(to: withoutDerivative(at: [shape[0], shape[1], copies, shape[2], shape[3]]))
    .reshaped(to: withoutDerivative(at: [shape[0], heads, shape[2], shape[3]]))
}

/// 0 where query `i` may see key `j`, and -infinity where `j` comes after it.
private func laterTokens(queries: Int, keys: Int) -> Tensor<Float> {
  var values = [Float](repeating: 0, count: queries * keys)
  for i in 0..<queries {
    for j in (keys - queries + i + 1)..<keys { values[i * keys + j] = -.infinity }
  }
  return Tensor(shape: [queries, keys], values: values)
}

/// The keys and values of the tokens seen so far, so that each new token is the only one
/// that has to be computed.
public struct KeyValueCache: Sendable {
  public private(set) var keys: Tensor<Float>?
  public private(set) var values: Tensor<Float>?

  public init() {}

  /// The number of tokens held.
  public var count: Int { keys?.shape[2] ?? 0 }

  /// Adds `[batch, keyHeads, tokens, size]` of new tokens and returns all of them.
  public mutating func append(
    keys new: Tensor<Float>, values newValues: Tensor<Float>
  ) -> (keys: Tensor<Float>, values: Tensor<Float>) {
    let all = keys.map { $0.concatenated(with: new, axis: 2) } ?? new
    let allValues = values.map { $0.concatenated(with: newValues, axis: 2) } ?? newValues
    (keys, values) = (all, allValues)
    return (all, allValues)
  }
}

/// Causal self-attention with rotary positions and grouped queries, as in Llama and Qwen.
public struct GroupedQueryAttention<Weight: FloatingElement>: Sendable {
  /// `[dimensions, heads * headSize]`.
  public var query: Tensor<Weight>
  /// `[dimensions, keyHeads * headSize]`, like `value`.
  public var key: Tensor<Weight>
  public var value: Tensor<Weight>
  /// `[heads * headSize, dimensions]`.
  public var output: Tensor<Weight>
  public var queryBias: Tensor<Float>?
  public var keyBias: Tensor<Float>?
  public var valueBias: Tensor<Float>?
  public var outputBias: Tensor<Float>?
  public let heads: Int
  public let keyHeads: Int
  public let rotaryBase: Float

  public init(
    query: Tensor<Weight>, key: Tensor<Weight>, value: Tensor<Weight>, output: Tensor<Weight>,
    heads: Int, keyHeads: Int, rotaryBase: Float = 10_000
  ) {
    precondition(
      heads > 0 && keyHeads > 0 && heads % keyHeads == 0 && query.shape[1] % heads == 0,
      "\(heads) heads and \(keyHeads) key heads do not fit \(query.shape)")
    precondition(
      key.shape[1] == query.shape[1] / heads * keyHeads && value.shape == key.shape,
      "the key and value weights do not match the heads")
    (self.query, self.key, self.value, self.output) = (query, key, value, output)
    (self.heads, self.keyHeads, self.rotaryBase) = (heads, keyHeads, rotaryBase)
  }

  /// `[batch, tokens, dimensions]`. The tokens follow those already in `cache`.
  public func callAsFunction(_ input: Tensor<Float>, cache: inout KeyValueCache) -> Tensor<Float> {
    precondition(input.rank == 3, "attention needs [batch, tokens, dimensions], got \(input.shape)")
    let (batch, tokens) = (input.shape[0], input.shape[1])
    let size = query.shape[1] / heads
    let past = cache.count
    func project(_ weight: Tensor<Weight>, _ bias: Tensor<Float>?, _ count: Int) -> Tensor<Float> {
      var result = input.times(weight)
      if let bias { result = result + bias }
      return result.reshaped(to: [batch, tokens, count, size]).transposed([0, 2, 1, 3])
    }
    let queries = project(query, queryBias, heads).rotated(offset: past, base: rotaryBase)
    let newKeys = project(key, keyBias, keyHeads).rotated(offset: past, base: rotaryBase)
    let (keys, values) = cache.append(keys: newKeys, values: project(value, valueBias, keyHeads))
    let mixed = scaledDotProductAttention(queries, keys, values, causal: true)
      .transposed([0, 2, 1, 3]).reshaped(to: [batch, tokens, heads * size])
    let result = mixed.times(output)
    return outputBias.map { result + $0 } ?? result
  }
}

/// `(silu(x gate) * (x up)) down`, the feed-forward part of Llama and Qwen.
public struct GatedFeedForward<Weight: FloatingElement>: Sendable {
  /// `[dimensions, hidden]`, like `up`.
  public var gate: Tensor<Weight>
  public var up: Tensor<Weight>
  /// `[hidden, dimensions]`.
  public var down: Tensor<Weight>

  public init(gate: Tensor<Weight>, up: Tensor<Weight>, down: Tensor<Weight>) {
    (self.gate, self.up, self.down) = (gate, up, down)
  }

  public func callAsFunction(_ input: Tensor<Float>) -> Tensor<Float> {
    (input.times(gate).silu() * input.times(up)).times(down)
  }
}

/// One layer of a Llama-style decoder: attention, then feed-forward, each on a normalized
/// copy and added back.
public struct DecoderBlock<Weight: FloatingElement> {
  public var attentionNorm: RMSNorm
  public var attention: GroupedQueryAttention<Weight>
  public var feedForwardNorm: RMSNorm
  public var feedForward: GatedFeedForward<Weight>

  public init(
    attentionNorm: RMSNorm, attention: GroupedQueryAttention<Weight>, feedForwardNorm: RMSNorm,
    feedForward: GatedFeedForward<Weight>
  ) {
    (self.attentionNorm, self.attention) = (attentionNorm, attention)
    (self.feedForwardNorm, self.feedForward) = (feedForwardNorm, feedForward)
  }

  public func callAsFunction(_ input: Tensor<Float>, cache: inout KeyValueCache) -> Tensor<Float> {
    let attended = input + attention(attentionNorm(input), cache: &cache)
    return attended + feedForward(feedForwardNorm(attended))
  }
}

/// The `k`th largest value (quickselect), without sorting them all.
private func largest(_ k: Int, of values: [Double]) -> Double {
  var values = values
  var (low, high) = (0, values.count - 1)
  let target = k - 1
  while low < high {
    let pivot = values[(low + high) / 2]
    var (i, j) = (low, high)
    while i <= j {
      while values[i] > pivot { i += 1 }
      while values[j] < pivot { j -= 1 }
      if i <= j {
        values.swapAt(i, j)
        i += 1
        j -= 1
      }
    }
    if target <= j { high = j } else if target >= i { low = i } else { break }
  }
  return values[target]
}

/// Picks the next token from a model's scores, in the order Hugging Face applies its settings:
/// temperature, then top-k, then top-p.
public struct Sampler: Sendable, Equatable {
  /// Below 1 favours likely tokens; 0 always takes the most likely one.
  public var temperature: Float
  /// Keeps this many of the most likely tokens; 0 keeps all.
  public var topK: Int
  /// Keeps the fewest most likely tokens whose probabilities reach this; 1 keeps all.
  public var topP: Float

  public init(temperature: Float = 1, topK: Int = 0, topP: Float = 1) {
    precondition(temperature >= 0, "a negative temperature")
    precondition(topK >= 0 && topP >= 0 && topP <= 1, "topK must be positive and topP in 0...1")
    (self.temperature, self.topK, self.topP) = (temperature, topK, topP)
  }

  public static let greedy = Sampler(temperature: 0)

  /// The probability of each token along the last axis, after the settings.
  public func probabilities(_ logits: Tensor<Float>) -> Tensor<Float> {
    precondition(logits.rank > 0 && logits.shape[logits.rank - 1] > 0, "no tokens to choose from")
    let classes = logits.shape[logits.rank - 1]
    let values = logits.values
    var result = [Float](repeating: 0, count: values.count)
    for start in stride(from: 0, to: values.count, by: classes) {
      let row = values[start..<start + classes]
      // A NaN would otherwise upset the order that the limits rely on.
      precondition(row.allSatisfy { !$0.isNaN }, "the scores contain NaN")
      if temperature == 0 {
        result[row.indices.max { row[$0] < row[$1] || (row[$0] == row[$1] && $0 > $1) }!] = 1
        continue
      }
      let scaled = row.map { Double($0) / Double(temperature) }
      let peak = scaled.max()!
      var weights = scaled.map { Darwin.exp($0 - peak) }
      if topK > 0 && topK < classes {
        let least = largest(topK, of: scaled)
        for i in 0..<classes where scaled[i] < least { weights[i] = 0 }
      }
      if topP < 1 {
        let total = weights.reduce(0, +)
        // Least likely first: drop while the running total stays within what may be left out.
        // Tokens already dropped need no sorting.
        let order = (0..<classes).filter { weights[$0] > 0 }.sorted { weights[$0] < weights[$1] }
        var running = 0.0
        for i in order.dropLast() {
          running += weights[i] / total
          if running > 1 - Double(topP) { break }
          weights[i] = 0
        }
      }
      let total = weights.reduce(0, +)
      for i in 0..<classes { result[start + i] = Float(weights[i] / total) }
    }
    return Tensor(shape: logits.shape, values: result)
  }

  /// A token for each row of `[..., tokens]`, with the last axis removed.
  public func callAsFunction(
    _ logits: Tensor<Float>, using generator: inout SeededGenerator
  ) -> Tensor<Int32> {
    if temperature == 0 { return logits.argmax(axis: -1) }
    let drawn = probabilities(logits).multinomial(1, using: &generator)
    return Tensor(shape: Array(logits.shape.dropLast()), values: drawn.values)
  }
}
