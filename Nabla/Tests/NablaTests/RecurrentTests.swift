import Foundation
import Nabla
import Testing

private func floats(_ shape: [Int], seed: UInt64 = 1) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: -1, high: 1, using: &generator)
}

private func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

/// `x W[:, column] + h U[:, column]` for row 0.
private func combine(
  _ x: Tensor<Float>, _ w: Tensor<Float>, _ h: Tensor<Float>, _ u: Tensor<Float>, _ column: Int
) -> (Float, Float) {
  var a: Float = 0, b: Float = 0
  for i in 0..<w.shape[0] { a += x[0, i] * w[i, column] }
  for i in 0..<u.shape[0] { b += h[0, i] * u[i, column] }
  return (a, b)
}

private func near(_ a: Tensor<Float>, _ b: Tensor<Float>, _ tolerance: Float = 1e-5) -> Bool {
  a.shape == b.shape && zip(a.values, b.values).allSatisfy { abs($0 - $1) <= tolerance }
}

@Suite struct RecurrentCellTests {
  @Test(arguments: [false, true])
  func plainCell(relu: Bool) {
    var generator = SeededGenerator(seed: 1)
    let cell = RNNCell(inputs: 3, hidden: 2, relu: relu, using: &generator)
    let x = floats([1, 3]), h = floats([1, 2], seed: 2)
    let out = cell(x, h)
    for j in 0..<2 {
      let (a, b) = combine(x, cell.inputWeight, h, cell.hiddenWeight, j)
      let sum = a + b + cell.bias[j] + cell.hiddenBias[j]
      #expect(abs(out[0, j] - (relu ? max(sum, 0) : tanh(sum))) < 1e-6)
    }
    checkLayerGradient(x) { cell($0, h) }
    checkLayerGradient(h) { cell(x, $0) }
  }

  @Test func longShortTermMemoryCell() {
    var generator = SeededGenerator(seed: 1)
    let cell = LSTMCell(inputs: 3, hidden: 2, using: &generator)
    let x = floats([1, 3]), state = floats([1, 4], seed: 2)
    let h = state.slice(0..<2, axis: 1)
    let out = cell(x, state)
    for j in 0..<2 {
      func part(_ k: Int) -> Float {
        let (a, b) = combine(x, cell.inputWeight, h, cell.hiddenWeight, k * 2 + j)
        return a + b + cell.bias[k * 2 + j] + cell.hiddenBias[k * 2 + j]
      }
      let memory = sigmoid(part(1)) * state[0, 2 + j] + sigmoid(part(0)) * tanh(part(2))
      #expect(abs(out[0, 2 + j] - memory) < 1e-6)
      #expect(abs(out[0, j] - sigmoid(part(3)) * tanh(memory)) < 1e-6)
    }
    checkLayerGradient(x) { cell($0, state) }
    checkLayerGradient(state) { cell(x, $0) }
  }

  @Test func gatedRecurrentCell() {
    var generator = SeededGenerator(seed: 1)
    let cell = GRUCell(inputs: 3, hidden: 2, using: &generator)
    let x = floats([1, 3]), h = floats([1, 2], seed: 2)
    let out = cell(x, h)
    for j in 0..<2 {
      func parts(_ k: Int) -> (Float, Float) {
        let (a, b) = combine(x, cell.inputWeight, h, cell.hiddenWeight, k * 2 + j)
        return (a + cell.bias[k * 2 + j], b + cell.hiddenBias[k * 2 + j])
      }
      let reset = sigmoid(parts(0).0 + parts(0).1)
      let update = sigmoid(parts(1).0 + parts(1).1)
      let new = tanh(parts(2).0 + reset * parts(2).1)
      #expect(abs(out[0, j] - ((1 - update) * new + update * h[0, j])) < 1e-6)
    }
    checkLayerGradient(x) { cell($0, h) }
    checkLayerGradient(h) { cell(x, $0) }
  }
}

@Suite struct RecurrentLayerTests {
  @Test func matchesSteppingTheCellsByHand() {
    var generator = SeededGenerator(seed: 3)
    let lstm = LSTM(inputs: 3, hidden: 4, layers: 2, bidirectional: true, using: &generator)
    #expect(lstm.cells.count == 4 && lstm.cells[2].inputWeight.shape == [8, 16])
    let x = floats([2, 5, 3])
    let start = floats([4, 2, 8], seed: 4)
    let result = lstm.run(x, from: start)
    #expect(result.output.shape == [2, 5, 8] && result.state.shape == [4, 2, 8])

    var input = x
    var finals: [Float] = []
    for layer in 0..<2 {
      var sides: [Tensor<Float>] = []
      for direction in 0..<2 {
        let cell = lstm.cells[layer * 2 + direction]
        var state = start.slice(layer * 2 + direction..<layer * 2 + direction + 1, axis: 0)
          .reshaped(to: [2, 8])
        var steps = [Tensor<Float>](repeating: .zeros([2, 1, 4]), count: 5)
        for t in direction == 0 ? Array(0..<5) : Array((0..<5).reversed()) {
          state = cell(input.slice(t..<t + 1, axis: 1).reshaped(to: [2, input.shape[2]]), state)
          steps[t] = state.slice(0..<4, axis: 1).reshaped(to: [2, 1, 4])
        }
        finals += state.values
        sides.append(steps.dropFirst().reduce(steps[0]) { $0.concatenated(with: $1, axis: 1) })
      }
      input = sides[0].concatenated(with: sides[1], axis: 2)
    }
    #expect(near(result.output, input))
    #expect(near(result.state, Tensor(shape: [4, 2, 8], values: finals)))
    #expect(near(lstm(x), lstm.run(x, from: lstm.zeroState(batch: 2)).output))
  }

  @Test func gradients() {
    var generator = SeededGenerator(seed: 3)
    let rnn = RNN(inputs: 2, hidden: 3, bidirectional: true, using: &generator)
    let gru = GRU(inputs: 2, hidden: 3, layers: 2, using: &generator)
    let lstm = LSTM(inputs: 2, hidden: 2, using: &generator)
    let x = floats([2, 4, 2])
    checkLayerGradient(x) { rnn($0) }
    checkLayerGradient(x) { gru($0) }
    checkLayerGradient(x) { lstm($0) }
    checkLayerGradient(floats([2, 2, 3])) { gru.run(x, from: $0).output }
    // One weight inside a layer, against a finite difference.
    let weights = gradient(at: lstm) { $0(x).sum().item() }
    func total(moving delta: Float) -> Float {
      var changed = lstm
      var values = changed.cells[0].hiddenWeight.values
      values[3] += delta
      changed.cells[0].hiddenWeight = Tensor(shape: [2, 8], values: values)
      return changed(x).sum().item()
    }
    let numeric = (total(moving: 5e-3) - total(moving: -5e-3)) / 1e-2
    #expect(abs(weights.cells.base[0].hiddenWeight.values[3] - numeric) < 1e-2)
    let g = gradient(at: gru) { $0(x).sum().item() }
    #expect(g.cells.base.count == 2)
  }

  @Test func dropoutOnlyBetweenLayersWhileTraining() {
    var generator = SeededGenerator(seed: 3)
    let one = GRU(inputs: 2, hidden: 8, dropout: 0.5, using: &generator)
    let two = GRU(inputs: 2, hidden: 8, layers: 2, dropout: 0.5, using: &generator)
    let x = floats([2, 4, 2])
    #expect(one(x, mode: .training) == one(x))
    #expect(two(x, mode: .training) != two(x))
  }

  /// The task needs memory: say which of two values came first.
  @Test func anLSTMLearnsToRememberTheFirstInput() {
    var generator = SeededGenerator(seed: 5)
    var lstm = LSTM(inputs: 1, hidden: 8, using: &generator)
    var out = Dense(inputs: 8, outputs: 1, using: &generator)
    var first: [Float] = []
    var values: [Float] = []
    for i in 0..<32 {
      let sign: Float = i % 2 == 0 ? 1 : -1
      first.append(sign)
      values += [sign, 0, 0, 0, 0, 0]
    }
    let x = Tensor<Float>(shape: [32, 6, 1], values: values)
    let want = Tensor<Float>(shape: [32, 1], values: first)
    var lstmOptimizer = Adam(for: lstm, learningRate: 0.05)
    var outOptimizer = Adam(for: out, learningRate: 0.05)
    var loss: Float = 0
    for _ in 0..<60 {
      let (value, g) = valueWithGradient(at: lstm, out) { lstm, out -> Float in
        let last = lstm(x).slice(5..<6, axis: 1).reshaped(to: [32, 8])
        return meanSquaredError(out(last), want)
      }
      loss = value
      lstmOptimizer.update(&lstm, with: g.0)
      outOptimizer.update(&out, with: g.1)
    }
    #expect(loss < 0.05, "loss \(loss)")
  }
}

@Suite struct AttentionAndTransformerTests {
  @Test func attentionMatchesPlainLoops() {
    var generator = SeededGenerator(seed: 7)
    let layer = MultiheadAttention(
      dimensions: 4, heads: 2, keyDimensions: 3, valueDimensions: 5, using: &generator)
    let q = floats([2, 3, 4]), k = floats([2, 5, 3], seed: 2), v = floats([2, 5, 5], seed: 3)
    let mask = Tensor<Float>(shape: [3, 5], values: (0..<15).map { $0 == 7 ? -.infinity : Float($0 % 3) * 0.1 })
    var padded = [Float](repeating: 0, count: 10)
    padded[5 + 4] = 1
    let padding = Tensor<Float>(shape: [2, 5], values: padded)
    let out = layer(q, k, v, mask: mask, padding: padding)
    #expect(out.shape == [2, 3, 4])

    func apply(_ dense: Dense, _ x: Tensor<Float>) -> Tensor<Float> {
      let s = x.shape
      return dense(x.reshaped(to: [s[0] * s[1], s[2]])).reshaped(to: [s[0], s[1], 4])
    }
    let (pq, pk, pv) = (apply(layer.query, q), apply(layer.key, k), apply(layer.value, v))
    var joined: [Float] = []
    for b in 0..<2 {
      for i in 0..<3 {
        for h in 0..<2 {
          var scores: [Float] = (0..<5).map { j in
            var dot: Float = 0
            for d in 0..<2 { dot += pq[b, i, h * 2 + d] * pk[b, j, h * 2 + d] }
            let ignored = b == 1 && j == 4
            return ignored ? -.infinity : dot / Float(2).squareRoot() + mask[i, j]
          }
          let total = scores.reduce(0) { $0 + exp($1) }
          scores = scores.map { exp($0) / total }
          for d in 0..<2 {
            joined.append((0..<5).reduce(0) { $0 + scores[$1] * pv[b, $1, h * 2 + d] })
          }
        }
      }
    }
    let want = layer.output(Tensor(shape: [6, 4], values: joined)).reshaped(to: [2, 3, 4])
    #expect(near(out, want))
    let weights = layer.weights(q, k, mask: mask, padding: padding)
    #expect(weights.shape == [2, 2, 3, 5] && weights[1, 0, 0, 4] == 0 && weights[0, 1, 1, 2] == 0)
    #expect(abs(weights.sum().item() - 12) < 1e-4)
    checkLayerGradient(q) { layer($0, k, v, mask: mask, padding: padding) }
    checkLayerGradient(k) { layer(q, $0, v, mask: mask, padding: padding) }
    checkLayerGradient(v) { layer(q, k, $0, mask: mask, padding: padding) }
  }

  @Test(arguments: [false, true])
  func encoderAndDecoderLayers(normalizeFirst: Bool) {
    var generator = SeededGenerator(seed: 8)
    let encoder = TransformerEncoderLayer(
      dimensions: 4, heads: 2, feedForward: 6, activation: .gelu(approximate: false), normalizeFirst: normalizeFirst,
      using: &generator)
    let x = floats([2, 3, 4])
    let norm = encoder.attentionNorm, second = encoder.feedForwardNorm
    let want: Tensor<Float>
    if normalizeFirst {
      let n = norm(x)
      let a = x + encoder.attention(n, n, n)
      want = a + encoder.feedForward(second(a))
    } else {
      let a = norm(x + encoder.attention(x, x, x))
      want = second(a + encoder.feedForward(a))
    }
    #expect(near(encoder(x), want))
    checkLayerGradient(x) { encoder($0) }

    let decoder = TransformerDecoderLayer(
      dimensions: 4, heads: 2, feedForward: 6, normalizeFirst: normalizeFirst, using: &generator)
    let memory = floats([2, 5, 4], seed: 9)
    #expect(decoder(x, memory: memory).shape == [2, 3, 4])
    checkLayerGradient(x) { decoder($0, memory: memory, mask: causalMask(3)) }
    checkLayerGradient(memory) { decoder(x, memory: $0) }
  }

  @Test func wholeTransformer() {
    var generator = SeededGenerator(seed: 8)
    let model = Transformer(
      dimensions: 4, heads: 2, encoderLayers: 2, decoderLayers: 2, feedForward: 8,
      using: &generator)
    let source = floats([2, 5, 4]), target = floats([2, 3, 4], seed: 2)
    let out = model(source, target, targetMask: causalMask(3))
    #expect(out.shape == [2, 3, 4])
    // With the causal mask, later targets do not change earlier outputs.
    var changed = target.values
    changed[8] += 5
    let other = model(
      source, Tensor(shape: target.shape, values: changed), targetMask: causalMask(3))
    #expect(other.values[0..<8] == out.values[0..<8] && other.values[8..<12] != out.values[8..<12])
    // Padded source tokens do not matter.
    var padding = [Float](repeating: 0, count: 10)
    padding[4] = 1
    var junk = source.values
    for i in 16..<20 { junk[i] = 100 }
    let mask = Tensor<Float>(shape: [2, 5], values: padding)
    #expect(
      near(
        model(source, target, sourcePadding: mask),
        model(Tensor(shape: source.shape, values: junk), target, sourcePadding: mask)))
    #expect(model(source, target, mode: .training) != model(source, target))
    // The output is normalized, so its plain sum is always zero: weight the values first.
    let weights = floats([2, 3, 4], seed: 3)
    let g = gradient(at: model) { ($0(source, target) * weights).sum().item() }
    #expect(g.encoder.layers.base.count == 2)
    #expect(g.decoder.layers.base[0].memoryAttention.key.weight.values.contains { $0 != 0 })
  }

  @Test func adaptiveSoftmax() {
    var generator = SeededGenerator(seed: 2)
    let layer = AdaptiveLogSoftmax(inputs: 16, classes: 20, cutoffs: [4, 10], using: &generator)
    #expect(layer.head.shape == [16, 6] && layer.projections[1].shape == [16, 1])
    let x = floats([5, 16])
    let all = layer.logProbabilities(x)
    #expect(all.shape == [5, 20])
    for row in 0..<5 {
      let total = (0..<20).reduce(Float(0)) { $0 + exp(all[row, $1]) }
      #expect(abs(total - 1) < 1e-5)
    }
    // No target falls in the last cluster.
    for targets: [Int32] in [[0, 3, 4, 9, 5], [19, 10, 2, 7, 12], [1, 1, 1, 1, 1]] {
      let want = -(0..<5).reduce(Float(0)) { $0 + all[$1, Int(targets[$1])] } / 5
      #expect(abs(layer.loss(x, targets: targets).item() - want) < 1e-5)
      checkLayerGradient(x) { layer.loss($0, targets: targets) }
    }
    let g = gradient(at: layer) { $0.loss(x, targets: [0, 1, 2, 3, 5]).item() }
    #expect(g.head.values.contains { $0 != 0 })
    #expect(layer.predict(x).shape == [5])
  }
}
