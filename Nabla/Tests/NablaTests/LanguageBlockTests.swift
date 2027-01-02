import Foundation
import Testing

@testable import Nabla

private func random(_ shape: [Int], _ generator: inout SeededGenerator) -> Tensor<Float> {
  .randomNormal(shape, using: &generator)
}

private func largestDifference(_ a: Tensor<Float>, _ b: Tensor<Float>) -> Float {
  #expect(a.shape == b.shape)
  return zip(a.values, b.values).reduce(0) { max($0, abs($1.0 - $1.1) / max(1, abs($1.1))) }
}

private func half(_ x: Tensor<Float>) -> Tensor<Float16> { x.cast(to: Float16.self) }

@Suite struct LanguageBlockTests {
  /// The kernel against the composed operations, over shapes around its 32 threads.
  @Test func fusedAttentionMatchesComposed() {
    var generator = SeededGenerator(seed: 1)
    let shapes: [(batch: Int, heads: Int, groups: Int, queries: Int, keys: Int, size: Int)] = [
      (1, 1, 1, 1, 1, 4), (1, 2, 1, 5, 5, 8), (2, 4, 2, 31, 31, 8), (1, 9, 3, 1, 33, 64),
      (2, 6, 2, 40, 100, 12), (1, 4, 4, 65, 65, 16), (1, 2, 2, 1, 500, 128),
    ]
    for s in shapes {
      let q = random([s.batch, s.heads, s.queries, s.size], &generator)
      let k = random([s.batch, s.groups, s.keys, s.size], &generator)
      let v = random([s.batch, s.groups, s.keys, s.size], &generator)
      for causal in [false, true] {
        let fused = scaledDotProductAttention(q, k, v, causal: causal)
        let composed = composedAttention(q, k, v, causal: causal)
        #expect(largestDifference(fused, composed) < 2e-5, "\(s) causal \(causal)")
      }
    }
  }

  /// Large scores must not overflow the running softmax.
  @Test func fusedAttentionWithLargeScores() {
    var generator = SeededGenerator(seed: 2)
    let q = random([1, 2, 70, 8], &generator) * Tensor(30)
    let k = random([1, 2, 70, 8], &generator) * Tensor(30)
    let v = random([1, 2, 70, 8], &generator)
    let fused = scaledDotProductAttention(q, k, v, causal: true)
    #expect(fused.values.allSatisfy { $0.isFinite })
    #expect(largestDifference(fused, composedAttention(q, k, v, causal: true)) < 1e-3)
  }

  @Test func attentionGradients() {
    var generator = SeededGenerator(seed: 3)
    let q = random([1, 4, 3, 4], &generator)
    let k = random([1, 2, 5, 4], &generator)
    let v = random([1, 2, 5, 4], &generator)
    checkLayerGradient(q) { scaledDotProductAttention($0, k, v, causal: true) }
    checkLayerGradient(k) { scaledDotProductAttention(q, $0, v, causal: true) }
    checkLayerGradient(v) { scaledDotProductAttention(q, k, $0) }
  }

  /// The single kernels against the same from ordinary operations.
  @Test func fusedNormAndRotationMatchComposed() {
    var generator = SeededGenerator(seed: 10)
    for (rows, width) in [(1, 2), (3, 30), (2, 32), (5, 34), (1, 576), (300, 64)] {
      let x = random([2, rows, width], &generator)
      let weights = random([width], &generator)
      let norm = x.rmsNormalized(weights, epsilon: 1e-5)
      #expect(largestDifference(norm, x.composedRMS(weights, epsilon: 1e-5)) < 2e-5)
      let turned = x.rotated(offset: 3)
      let angles = x.rotated(offset: 3, base: 10_000)
      #expect(turned == angles)
    }
    let x = random([2, 3, 4], &generator)
    let weights = random([4], &generator)
    checkLayerGradient(x) { $0.rmsNormalized(weights, epsilon: 1e-5) }
    checkLayerGradient(weights) { x.rmsNormalized($0, epsilon: 1e-5) }
  }

  @Test func rotaryPositions() {
    var generator = SeededGenerator(seed: 4)
    let x = random([2, 3, 6], &generator)
    // Position 0 is not turned, and turning keeps lengths.
    let turned = x.rotated()
    for column in 0..<6 { #expect(turned[0, 0, column] == x[0, 0, column]) }
    let lengths = (turned * turned).sum(axes: [-1])
    #expect(largestDifference(lengths, (x * x).sum(axes: [-1])) < 1e-5)
    // Later tokens can be turned on their own.
    let last = x.slice(2..<3, axis: 1).rotated(offset: 2)
    #expect(largestDifference(last, turned.slice(2..<3, axis: 1)) < 1e-6)
    checkLayerGradient(x) { $0.rotated(offset: 7) }
  }

  /// A few rows take a different kernel from many.
  @Test func thinProducts() {
    var generator = SeededGenerator(seed: 8)
    for rows in [1, 2, 7, 8, 9] {
      for (inner, columns) in [(1, 1), (5, 3), (64, 64), (576, 579), (33, 1000)] {
        let x = random([rows, inner], &generator)
        let w = random([inner, columns], &generator)
        let (a, b) = (x.values, w.values)
        var expected = [Float](repeating: 0, count: rows * columns)
        for r in 0..<rows {
          for c in 0..<columns {
            var sum = 0.0
            for k in 0..<inner { sum += Double(a[r * inner + k]) * Double(b[k * columns + c]) }
            expected[r * columns + c] = Float(sum)
          }
        }
        let want = Tensor(shape: [rows, columns], values: expected)
        let difference = largestDifference(matmul(x, w), want)
        #expect(difference < 1e-4)
        let narrow = half(w)
        let exact = matmul(x, narrow.cast(to: Float.self))
        #expect(largestDifference(x.times(narrow), exact) < 1e-4)
        let both = matmul(half(x), narrow).cast(to: Float.self)
        #expect(both.shape == [rows, columns])
      }
    }
    let batched = matmul(random([3, 2, 4], &generator), random([3, 4, 6], &generator))
    #expect(batched.shape == [3, 2, 6])
  }

  @Test func topKPicksTheLargest() {
    var generator = SeededGenerator(seed: 9)
    let logits = random([1, 5000], &generator)
    let values = logits.values
    for k in [1, 2, 50, 4999] {
      let least = values.sorted(by: >)[k - 1]
      let kept = Sampler(topK: k).probabilities(logits).values
      #expect(kept.indices.allSatisfy { (kept[$0] > 0) == (values[$0] >= least) })
    }
  }

  @Test func float16Weights() {
    var generator = SeededGenerator(seed: 5)
    // Sizes on both sides of the kernel's 16 and 24 wide tiles.
    for (rows, inner, columns) in [(1, 1, 1), (1, 576, 576), (3, 17, 9), (70, 64, 130), (5, 8, 1000)] {
      let x = random([rows, inner], &generator)
      let w = half(random([inner, columns], &generator))
      let exact = matmul(x, w.cast(to: Float.self))
      #expect(largestDifference(x.times(w), exact) < 2e-5, "\(rows) \(inner) \(columns)")
    }
    let x = random([2, 3, 4], &generator)
    let w = half(random([4, 5], &generator))
    #expect(x.times(w).shape == [2, 3, 5])
    checkLayerGradient(x) { $0.times(w) }
  }

  private func block(_ generator: inout SeededGenerator) -> DecoderBlock<Float16> {
    func weight(_ rows: Int, _ columns: Int) -> Tensor<Float16> {
      half(random([rows, columns], &generator) * Tensor(0.2))
    }
    return DecoderBlock(
      attentionNorm: RMSNorm(dimensions: 32),
      attention: GroupedQueryAttention(
        query: weight(32, 32), key: weight(32, 16), value: weight(32, 16), output: weight(32, 32),
        heads: 4, keyHeads: 2),
      feedForwardNorm: RMSNorm(dimensions: 32),
      feedForward: GatedFeedForward(gate: weight(32, 48), up: weight(32, 48), down: weight(48, 32)))
  }

  /// A few tokens, then one at a time, gives what all at once gives.
  @Test func cachedStepsMatchOnePass() {
    var generator = SeededGenerator(seed: 6)
    let model = block(&generator)
    let x = random([2, 40, 32], &generator)
    var whole = KeyValueCache()
    let expected = model(x, cache: &whole)
    var cache = KeyValueCache()
    var pieces = [model(x.slice(0..<5, axis: 1), cache: &cache)]
    for t in 5..<40 { pieces.append(model(x.slice(t..<t + 1, axis: 1), cache: &cache)) }
    #expect(cache.count == 40 && whole.count == 40)
    #expect(largestDifference(Tensor.concatenated(pieces, axis: 1), expected) < 2e-5)
    // A later token does not change an earlier output.
    var other = KeyValueCache()
    let shortened = model(x.slice(0..<7, axis: 1), cache: &other)
    #expect(largestDifference(shortened, expected.slice(0..<7, axis: 1)) < 2e-5)
  }

  @Test func sampling() {
    var generator = SeededGenerator(seed: 7)
    let logits = Tensor<Float>(shape: [2, 4], values: [1, 5, 2, 5, -3, -2, 9, 0])
    #expect(Sampler.greedy(logits, using: &generator).values == [1, 2])
    #expect(Sampler.greedy.probabilities(logits).values == [0, 1, 0, 0, 0, 0, 1, 0])
    #expect(Sampler(topK: 1)(logits, using: &generator).values[1] == 2)
    // A very small temperature must not overflow.
    let sharp = Sampler(temperature: 1e-30).probabilities(logits)
    #expect(sharp.values == [0, 0.5, 0, 0.5, 0, 0, 1, 0])
    var counts = [0, 0, 0, 0]
    for _ in 0..<4000 {
      counts[Int(Sampler(topK: 2)(logits.slice(0..<1, axis: 0), using: &generator).values[0])] += 1
    }
    #expect(counts[0] == 0 && counts[2] == 0 && abs(counts[1] - 2000) < 150)
  }
}

private let fixtures = ProcessInfo.processInfo.environment["NABLA_LLM_FIXTURES"]

private struct Fixtures: Decodable {
  struct Blob: Decodable {
    let shape: [Int]
    let data: [Float]
  }
  let tensors: [String: Blob]
  let settings: [[Float]]

  subscript(_ name: String) -> Tensor<Float> {
    Tensor(shape: tensors[name]!.shape, values: tensors[name]!.data)
  }
}

@Suite(.enabled(if: fixtures != nil)) struct LanguageFixturesTests {
  private func block<Weight: FloatingElement>(
    _ f: Fixtures, _ type: Weight.Type
  ) -> DecoderBlock<Weight> {
    func weight(_ name: String) -> Tensor<Weight> { f[name + ".weight"].cast(to: Weight.self) }
    var attention = GroupedQueryAttention(
      query: weight("self_attn.q_proj"), key: weight("self_attn.k_proj"),
      value: weight("self_attn.v_proj"), output: weight("self_attn.o_proj"),
      heads: 8, keyHeads: 2)
    attention.queryBias = f["self_attn.q_proj.bias"]
    attention.keyBias = f["self_attn.k_proj.bias"]
    attention.valueBias = f["self_attn.v_proj.bias"]
    attention.outputBias = f["self_attn.o_proj.bias"]
    var first = RMSNorm(dimensions: 64)
    first.scale = f["input_layernorm.weight"]
    var second = RMSNorm(dimensions: 64)
    second.scale = f["post_attention_layernorm.weight"]
    return DecoderBlock(
      attentionNorm: first, attention: attention, feedForwardNorm: second,
      feedForward: GatedFeedForward(
        gate: weight("mlp.gate_proj"), up: weight("mlp.up_proj"), down: weight("mlp.down_proj")))
  }

  private func check<Weight: FloatingElement>(_ f: Fixtures, _ type: Weight.Type) {
    let model = block(f, type)
    let x = f["input"]
    var cache = KeyValueCache()
    var second = KeyValueCache()
    let results = [
      ("norm", model.attentionNorm(x)), ("mlp", model.feedForward(x)),
      ("attention", model.attention(x, cache: &cache)), ("block", model(x, cache: &second)),
    ]
    for (name, result) in results {
      let difference = largestDifference(result, f[name])
      print("LLM \(Weight.self) \(name): \(difference)")
      #expect(difference < 1e-5, "\(name) with \(Weight.self)")
    }
  }

  @Test func matchesHuggingFace() throws {
    let f = try JSONDecoder().decode(
      Fixtures.self, from: Data(contentsOf: URL(fileURLWithPath: fixtures!)))
    check(f, Float.self)
    check(f, Float16.self)
    let rope = largestDifference(f["rope_input"].rotated(offset: 100), f["rope"])
    print("LLM rope: \(rope)")
    #expect(rope < 1e-5)
    for (i, s) in f.settings.enumerated() {
      let sampler = Sampler(temperature: s[0], topK: Int(s[1]), topP: s[2])
      let difference = largestDifference(
        sampler.probabilities(f["logits"]), f["probabilities\(i)"])
      print("LLM sampling \(s): \(difference)")
      #expect(difference < 1e-5)
    }
  }
}
