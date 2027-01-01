import Nabla
import Testing

private func floats(_ shape: [Int], seed: UInt64 = 1) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: -1, high: 1, using: &generator)
}

/// Compares the gradient of a sum of the output with finite differences, in Float.
func checkLayerGradient(
  _ x: Tensor<Float>, tolerance: Float = 2e-2, sourceLocation: SourceLocation = #_sourceLocation,
  _ f: @escaping @differentiable(reverse) (Tensor<Float>) -> Tensor<Float>
) {
  var generator = SeededGenerator(seed: 99)
  let weights = Tensor<Float>.randomUniform(f(x).shape, low: -1, high: 1, using: &generator)
  let analytic = gradient(at: x) { (f($0) * weights).sum().item() }
  #expect(analytic.shape == x.shape, sourceLocation: sourceLocation)
  let step: Float = 5e-3
  for i in 0..<x.count {
    var plus = x.values, minus = x.values
    plus[i] += step
    minus[i] -= step
    let numeric =
      ((f(Tensor(shape: x.shape, values: plus)) * weights).sum().item()
        - (f(Tensor(shape: x.shape, values: minus)) * weights).sum().item()) / (2 * step)
    let got = analytic.values[i]
    if !(abs(got - numeric) <= tolerance * max(1, abs(numeric))) {
      Issue.record("element \(i): \(got) is not \(numeric)", sourceLocation: sourceLocation)
      return
    }
  }
}

@Suite struct DropoutVariantTests {
  @Test func channelDropoutRemovesWholeChannels() {
    let layer = ChannelDropout(rate: 0.5, seed: 3)
    let x = Tensor<Float>(shape: [4, 5, 5, 8], repeating: 1)
    #expect(layer(x) == x)
    let y = layer(x, mode: .training)
    var dropped = 0
    for b in 0..<4 {
      for c in 0..<8 {
        let first = y[b, 0, 0, c]
        #expect(first == 0 || first == 2)
        #expect((0..<5).allSatisfy { i in (0..<5).allSatisfy { y[b, i, $0, c] == first } })
        if first == 0 { dropped += 1 }
      }
    }
    #expect(dropped > 4 && dropped < 28)
    let g = gradient(at: x) { layer($0, mode: .training).sum().item() }
    #expect(g.values.allSatisfy { $0 == 0 || $0 == 2 })
  }

  @Test(arguments: [false, true])
  func alphaDropoutKeepsMeanAndVariance(wholeChannels: Bool) {
    let layer = AlphaDropout(rate: 0.2, wholeChannels: wholeChannels, seed: 5)
    var generator = SeededGenerator(seed: 1)
    let x = Tensor<Float>.randomNormal([4000, 50], using: &generator)
    #expect(layer(x) == x)
    let y = layer(x, mode: .training).values
    let mean = y.reduce(0, +) / Float(y.count)
    let variance = y.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(y.count)
    #expect(abs(mean) < 0.03 && abs(variance - 1) < 0.05, "\(mean) \(variance)")
  }
}

@Suite struct LinearAndContainerTests {
  @Test func bilinearMatchesPlainLoops() {
    var generator = SeededGenerator(seed: 2)
    let layer = Bilinear(first: 3, second: 4, outputs: 2, using: &generator)
    let a = floats([5, 3])
    let b = floats([5, 4], seed: 2)
    let out = layer(a, b)
    #expect(out.shape == [5, 2])
    for row in 0..<5 {
      for k in 0..<2 {
        var sum: Float = layer.bias[k]
        for i in 0..<3 {
          for j in 0..<4 { sum += a[row, i] * layer.weight[i, k, j] * b[row, j] }
        }
        #expect(abs(out[row, k] - sum) < 1e-5)
      }
    }
    checkLayerGradient(a) { layer($0, b) }
    checkLayerGradient(b) { layer(a, $0) }
    let g = gradient(at: layer) { $0(a, b).sum().item() }
    #expect(g.weight.shape == [3, 2, 4] && g.bias.values == [5, 5])
  }

  @Test(arguments: [EmbeddingBag.Pooling.sum, .mean, .max])
  func embeddingBag(pooling: EmbeddingBag.Pooling) {
    var generator = SeededGenerator(seed: 2)
    let bag = EmbeddingBag(vocabulary: 6, dimensions: 3, pooling: pooling, using: &generator)
    let ids = Tensor<Int32>(shape: [2, 3], values: [1, 4, 1, 0, 2, 5])
    let out = bag(ids)
    for (row, members) in [[1, 4, 1], [0, 2, 5]].enumerated() {
      for d in 0..<3 {
        let values = members.map { bag.table[$0, d] }
        let want: Float =
          pooling == .sum
          ? values.reduce(0, +) : pooling == .mean ? values.reduce(0, +) / 3 : values.max()!
        #expect(abs(out[row, d] - want) < 1e-6)
      }
    }
    let g = gradient(at: bag) { $0(ids).sum().item() }
    #expect(g.table.shape == [6, 3] && g.table[3, 0] == 0)
    #expect(abs(g.table.sum().item() - (pooling == .sum ? 18 : 6)) < 1e-5)
  }

  @Test func flattenAndUnflatten() {
    let x = floats([2, 3, 4, 5])
    #expect(Flatten()(x).shape == [2, 60])
    #expect(Flatten(from: 1, to: 2)(x).shape == [2, 12, 5])
    #expect(Unflatten(axis: 1, into: [3, 20])(Flatten()(x)).shape == [2, 3, 20])
    #expect(x.unflattened(axis: -1, into: [5, 1]).shape == [2, 3, 4, 5, 1])
    #expect(Identity()(x) == x)
    checkLayerGradient(floats([2, 3, 2])) { $0.flattened().unflattened(axis: 1, into: [2, 3]) }
  }

  @Test func stackRunsEveryLayerAndTrains() {
    var generator = SeededGenerator(seed: 2)
    var model = LayerStack(
      (0..<3).map { _ in Dense(inputs: 4, outputs: 4, activation: .tanh, using: &generator) })
    let x = floats([6, 4])
    #expect(model(x) == model.layers[2](model.layers[1](model.layers[0](x))))
    checkLayerGradient(x) { model($0) }
    var optimizer = Adam(for: model, learningRate: 0.02)
    let before = meanSquaredError(model(x), x * 0.3)
    var last = before
    for _ in 0..<60 {
      let (loss, g) = valueWithGradient(at: model) { meanSquaredError($0(x), x * 0.3) }
      optimizer.update(&model, with: g)
      last = loss
    }
    #expect(last < before * 0.5, "\(before) \(last)")
    #expect(LayerStack<Dense>([])(x) == x)
  }
}
