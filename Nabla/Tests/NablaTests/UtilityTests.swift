import Nabla
import Testing

private func floats(_ shape: [Int], seed: UInt64 = 1) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: -1, high: 1, using: &generator)
}

private func near(_ a: Tensor<Float>, _ b: Tensor<Float>, _ tolerance: Float = 1e-5) -> Bool {
  a.shape == b.shape && zip(a.values, b.values).allSatisfy { abs($0 - $1) <= tolerance }
}

@Suite struct UtilityTests {
  @Test func gradientClipping() {
    var generator = SeededGenerator(seed: 1)
    var model = Dense(inputs: 2, outputs: 1, using: &generator)
    model.weight = Tensor(shape: [2, 1], values: [3, -4])
    model.bias = Tensor(shape: [1], values: [12])
    let g = model.parameterValues
    #expect(g.totalNorm() == 13 && g.totalNorm(p: 1) == 19 && g.totalNorm(p: .infinity) == 12)
    var clipped = g
    #expect(clipped.clipNorm(to: 100) == 13 && clipped.weight == g.weight)
    #expect(clipped.clipNorm(to: 1) == 13 && abs(clipped.totalNorm() - 1) < 1e-5)
    clipped = g
    clipped.clipValues(to: 3.5)
    #expect(clipped.weight.values == [3, -3.5] && clipped.bias.values == [3.5])
  }

  @Test func parametersAsOneVector() {
    var generator = SeededGenerator(seed: 1)
    var model = Sequential(
      Dense(inputs: 2, outputs: 3, using: &generator), Dense(inputs: 3, outputs: 1, using: &generator))
    let flat = model.flattenedParameters()
    #expect(flat.shape == [13] && Array(flat.values[0..<6]) == model.first.weight.values)
    model.setFlattenedParameters(Tensor(shape: [13], values: (0..<13).map { Float($0) }))
    #expect(model.first.bias.values == [6, 7, 8] && model.second.bias.values == [12])
    model.setFlattenedParameters(flat)
    #expect(model.flattenedParameters() == flat)
  }

  @Test func weightSpectralAndOrthogonalForms() {
    let v = floats([4, 3])
    let g = Tensor<Float>(shape: [3], values: [1, 2, 3])
    let w = v.weightNormalized(magnitude: g)
    for c in 0..<3 {
      let norm = (0..<4).reduce(Float(0)) { $0 + w[$1, c] * w[$1, c] }.squareRoot()
      #expect(abs(norm - g[c]) < 1e-5)
    }
    checkLayerGradient(v) { $0.weightNormalized(magnitude: g) }

    let diagonal = Tensor<Float>(shape: [2, 2], values: [3, 0, 0, 1])
    #expect(near(diagonal.spectralNormalized(), diagonal / Tensor(3), 1e-4))
    let s = floats([3, 4, 5]).spectralNormalized(iterations: 100)
    #expect(s.shape == [3, 4, 5])
    #expect(near(s.spectralNormalized(iterations: 100), s, 1e-4))
    checkLayerGradient(diagonal) { $0.spectralNormalized() }

    let q = floats([5, 3]).orthogonalized()
    let identity = Tensor<Float>(shape: [3, 3], values: [1, 0, 0, 0, 1, 0, 0, 0, 1])
    #expect(near(matmul(q.transposed(), q), identity, 1e-4))
    #expect(floats([3, 1]).orthogonalized().shape == [3, 1])
    checkLayerGradient(floats([4, 3])) { $0.orthogonalized() }
  }

  @Test func pruning() {
    let w = Tensor<Float>(shape: [2, 3], values: [1, -6, 2, -5, 3, 4])
    #expect(Pruning.smallest(w, amount: 0.5).values == [0, 1, 0, 1, 0, 1])
    #expect(Pruning.smallest(w, amount: 0).values == [1, 1, 1, 1, 1, 1])
    #expect(Pruning.smallest(w, amount: 1).values == [0, 0, 0, 0, 0, 0])
    let both = Pruning.global([w, Tensor(shape: [2], values: [0.5, 100])], amount: 0.25)
    #expect(both[0].values == [0, 1, 1, 1, 1, 1] && both[1].values == [0, 1])
    var generator = SeededGenerator(seed: 1)
    let random = Pruning.random([10, 10], amount: 0.3, using: &generator)
    #expect(random.values.filter { $0 == 0 }.count == 30)
    // Column norms are 26, 45 and 20 squared.
    #expect(Pruning.structured(w, amount: 0.34).values == [1, 1, 0, 1, 1, 0])
    #expect(Pruning.structured(w, amount: 0.5, axis: 0).values == [0, 0, 0, 1, 1, 1])
    #expect(Pruning.structured(w, amount: 0.34, n: .infinity).values == [1, 1, 0, 1, 1, 0])
  }

  @Test func fusingBatchNorm() {
    var generator = SeededGenerator(seed: 2)
    var norm = BatchNorm(channels: 3)
    norm.scale = Tensor(shape: [3], values: [2, 0.5, -1])
    norm.offset = Tensor(shape: [3], values: [1, -1, 0])
    let dense = Dense(inputs: 4, outputs: 3, using: &generator)
    for _ in 0..<3 { _ = norm(dense(floats([6, 4])), mode: .training) }
    let x = floats([5, 4], seed: 7)
    #expect(near(dense.fused(with: norm)(x), norm(dense(x))))
    let conv = Conv2D(inputs: 2, outputs: 3, size: 3, using: &generator)
    let image = floats([2, 5, 5, 2])
    #expect(near(conv.fused(with: norm)(image), norm(conv(image))))
  }

  @Test func paddingSequences() {
    let a = floats([2, 3]), b = floats([4, 3], seed: 2), c = floats([0, 3])
    let batch = padSequences([a, b, c], value: 9)
    #expect(batch.shape == [3, 4, 3] && batch[0, 2, 0] == 9 && batch[2, 0, 0] == 9)
    let back = unpadSequences(batch, lengths: [2, 4, 0])
    #expect(back == [a, b, c])
  }
}
