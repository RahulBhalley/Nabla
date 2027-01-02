import Nabla
import Testing

@Suite struct LibraryGapTests {
  /// The same positions as a plain loop, including ties, on whichever device is set.
  @Test func argmaxMatchesALoop() {
    var generator = SeededGenerator(seed: 3)
    // Whole numbers, so that there are ties.
    let noise = Tensor<Float>.randomUniform([7, 301, 5], using: &generator)
    let tensor = Tensor(shape: noise.shape, values: noise.values.map { ($0 * 20).rounded() })
    for axis in 0..<3 {
      let shape = tensor.shape
      let size = shape[axis]
      let inner = shape[(axis + 1)...].reduce(1, *)
      let values = tensor.values
      let expected: [Int32] = (0..<values.count / size).map { (i: Int) -> Int32 in
        let start = i / inner * size * inner + i % inner
        let row: [Float] = (0..<size).map { (k: Int) -> Float in values[start + k * inner] }
        let largest: Float = row.max()!
        return Int32(row.firstIndex(of: largest)!)
      }
      let result = tensor.argmax(axis: axis)
      #expect(result.values == expected)
      var newShape = shape
      newShape.remove(at: axis)
      #expect(result.shape == newShape)
    }
  }

  @Test func argmaxInFloat16() {
    let values: [Float16] = [1, 9, 9, -2, 0, 3]
    #expect(Tensor<Float16>(shape: [2, 3], values: values).argmax(axis: 1).values == [1, 2])
  }

  @Test func argmaxOfOneRow() {
    #expect(Tensor<Float>(shape: [4], values: [-3, -1, -1, -2]).argmax(axis: 0).values == [1])
    #expect(Tensor<Float>(shape: [1], values: [5]).argmax(axis: 0).values == [0])
  }

  /// Attention with a mask and padding matches masking each score by hand.
  @Test func attentionMasksAndPadding() {
    var generator = SeededGenerator(seed: 5)
    let attention = MultiheadAttention(dimensions: 4, heads: 2, using: &generator)
    let x = Tensor<Float>.randomNormal([2, 3, 4], using: &generator)
    let mask = causalMask(3)
    let padding = Tensor<Float>(shape: [2, 3], values: [0, 0, 1, 0, 0, 0])
    for (m, p) in [(mask, padding), (nil, padding), (mask, nil), (nil, nil)]
      as [(Tensor<Float>?, Tensor<Float>?)]
    {
      let weights = attention.weights(x, x, mask: m, padding: p)
      #expect(weights.shape == [2, 2, 3, 3])
      for b in 0..<2 {
        for h in 0..<2 {
          for q in 0..<3 {
            var total: Float = 0
            for k in 0..<3 {
              let blocked = (m != nil && k > q) || (p != nil && p![b, k] != 0)
              if blocked { #expect(weights[b, h, q, k] == 0) } else { #expect(weights[b, h, q, k] > 0) }
              total += weights[b, h, q, k]
            }
            #expect(abs(total - 1) < 1e-5)
          }
        }
      }
      let output = attention(x, x, x, mask: m, padding: p)
      #expect(output.shape == x.shape)
      let finite = output.values.allSatisfy { $0.isFinite }
      #expect(finite)
    }
  }

  @Test func multinomialFollowsTheWeights() {
    var generator = SeededGenerator(seed: 7)
    let weights = Tensor<Float>(shape: [2, 4], values: [1, 0, 3, 0, 0, 0, 0, 2])
    let drawn = weights.multinomial(20_000, using: &generator)
    #expect(drawn.shape == [2, 20_000])
    let first = drawn.values[..<20_000]
    let onlyThese = first.allSatisfy { $0 == 0 || $0 == 2 }
    #expect(onlyThese)
    #expect(abs(Float(first.filter { $0 == 2 }.count) / 20_000 - 0.75) < 0.015)
    let last = drawn.values[20_000...].allSatisfy { $0 == 3 }
    #expect(last)
  }

  @Test func multinomialWithoutReplacementNeverRepeats() {
    var generator = SeededGenerator(seed: 9)
    let weights = Tensor<Float>(shape: [5], values: [0.1, 0, 1e-8, 5, 2])
    for _ in 0..<200 {
      let drawn = weights.multinomial(4, replacement: false, using: &generator).values
      #expect(drawn.sorted() == [0, 2, 3, 4])
    }
    #expect(weights.multinomial(0, using: &generator).shape == [0])
  }

  /// Both biases add up, and each gets the same gradient, as in PyTorch.
  @Test func recurrentCellsHaveTwoBiases() {
    var generator = SeededGenerator(seed: 11)
    let cell = LSTMCell(inputs: 3, hidden: 2, using: &generator)
    #expect(cell.bias.shape == [8] && cell.hiddenBias.shape == [8])
    #expect(cell.bias != cell.hiddenBias)
    let x = Tensor<Float>.randomNormal([4, 3], using: &generator)
    let state = cell.zeroState(batch: 4)
    let g = gradient(at: cell) { (cell: LSTMCell) -> Float in cell(x, state).sum().item() }
    #expect(g.bias == g.hiddenBias)
    #expect(GRUCell(inputs: 3, hidden: 2, using: &generator).hiddenBias.shape == [6])
    #expect(RNNCell(inputs: 3, hidden: 2, using: &generator).hiddenBias.shape == [2])
  }
}
