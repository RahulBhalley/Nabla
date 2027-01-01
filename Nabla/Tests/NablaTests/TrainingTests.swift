import Nabla
import Testing

@Model
struct Weights {
  var w: Tensor<Float>
}

@Model
struct Chain {
  var layers: [Dense]
  @noDerivative var used: Int

  @differentiable(reverse)
  func callAsFunction(_ x: Tensor<Float>) -> Tensor<Float> {
    var y = x
    for i in 0..<withoutDerivative(at: used) { y = layers[i](y, mode: .training) }
    return y
  }
}

private func close(_ a: [Float], _ b: [Float], _ tolerance: Float = 1e-5,
  sourceLocation: SourceLocation = #_sourceLocation
) {
  #expect(
    a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) <= tolerance }, "\(a) is not \(b)",
    sourceLocation: sourceLocation)
}

private func vector(_ values: [Float]) -> Tensor<Float> {
  Tensor(shape: [values.count], values: values)
}

@Suite struct OptimizerTests {
  let gradient = Weights.TangentVector(w: vector([2, -3]))

  @Test func sgdWithMomentum() {
    var model = Weights(w: vector([1, 1]))
    var optimizer = SGD(for: model, learningRate: 0.1, momentum: 0.9)
    optimizer.update(&model, with: gradient)
    close(model.w.values, [0.8, 1.3])
    optimizer.update(&model, with: gradient)
    close(model.w.values, [0.42, 1.87])
  }

  @Test func adamStepsByTheLearningRateForAConstantGradient() {
    var model = Weights(w: vector([1, 1]))
    var optimizer = Adam(for: model, learningRate: 0.1)
    optimizer.update(&model, with: gradient)
    close(model.w.values, [0.9, 1.1])
    optimizer.update(&model, with: gradient)
    close(model.w.values, [0.8, 1.2])
  }

  @Test func weightDecayShrinksParametersWithoutAGradient() {
    var model = Weights(w: vector([1, -2]))
    var optimizer = Adam(for: model, learningRate: 0.1, weightDecay: 0.5)
    optimizer.update(&model, with: .zero)
    close(model.w.values, [0.95, -1.9])
  }

  @Test func arraysOfLayersIncludingAnUnusedOne() {
    var generator = SeededGenerator(seed: 1)
    var model = Chain(
      layers: [
        Dense(inputs: 2, outputs: 2, using: &generator),
        Dense(inputs: 2, outputs: 2, using: &generator),
      ], used: 1)
    let untouched = model.layers[1].weight
    let x = Tensor<Float>.ones([3, 2])
    var optimizer = Adam(for: model, learningRate: 0.05)
    let start = meanSquaredError(model(x), x)
    for _ in 0..<200 {
      let g = Nabla.gradient(at: model) { meanSquaredError($0(x), x) }
      optimizer.update(&model, with: g)
    }
    #expect(meanSquaredError(model(x), x) < start / 100)
    #expect(model.layers[1].weight == untouched)
    #expect(model.parameterValues.layers.base.count == 2)
  }
}

@Suite struct LayerTests {
  @Test func denseAndSequentialShapes() {
    var generator = SeededGenerator(seed: 1)
    let model = Sequential(
      Dense(inputs: 4, outputs: 3, activation: .relu, using: &generator),
      Sequential(
        LayerNorm(dimensions: 3),
        Dense(inputs: 3, outputs: 2, using: &generator)))
    let x = Tensor<Float>.randomNormal([5, 4], using: &generator)
    #expect(model(x).shape == [5, 2])
    let g = gradient(at: model) { $0(x).sum().item() }
    #expect(g.first.weight.shape == [4, 3])
    #expect(g.second.first.scale.shape == [3])
    #expect(g.first.weight.values.contains { $0 != 0 })
  }

  @Test func dropoutOnlyActsWhileTraining() {
    let dropout = Dropout(rate: 0.4, seed: 5)
    let x = Tensor<Float>.ones([10_000])
    #expect(dropout(x) == x)
    let y = dropout(x, mode: .training)
    let dropped = y.values.filter { $0 == 0 }.count
    #expect(abs(Float(dropped) / 10_000 - 0.4) < 0.02)
    #expect(y.values.allSatisfy { $0 == 0 || abs($0 - 1 / 0.6) < 1e-6 })
    // The gradient uses the same mask as the value it belongs to.
    let (value, back) = valueWithPullback(at: x) { dropout($0, mode: .training) }
    #expect(back(Tensor<Float>.ones([10_000])) == value)
  }

  @Test func embeddingLooksUpRowsAndAccumulatesRepeats() {
    var generator = SeededGenerator(seed: 1)
    let embedding = Embedding(vocabulary: 4, dimensions: 2, using: &generator)
    let ids = Tensor<Int32>(shape: [1, 3], values: [2, 0, 2])
    #expect(embedding(ids).shape == [1, 3, 2])
    let g = gradient(at: embedding) { $0(ids).sum().item() }
    #expect(g.table.values == [1, 1, 0, 0, 2, 2, 0, 0])
  }

  @Test func rowGradient() {
    checkGradient(random([3, 2])) { $0.rows([2, 0, 2]) }
  }

  @Test func layerNormalization() {
    let x = random([3, 5], low: -4, high: 4)
    let y = x.normalizedLastAxis(epsilon: 0)
    expectClose(y.mean(axes: [1]), T.zeros([3]))
    expectClose((y * y).mean(axes: [1]), T.ones([3]))
    checkGradient(x) { $0.normalizedLastAxis(epsilon: 1e-5) }
  }
}

@Suite struct LossTests {
  @Test func crossEntropyValueAndGradient() {
    let logits = T.zeros([2, 4])
    let labels = Tensor<Int32>(shape: [2], values: [1, 3])
    #expect(abs(softmaxCrossEntropy(logits: logits, labels: labels) - 1.3862943611) < 1e-8)
    let g = gradient(at: random([2, 4])) { softmaxCrossEntropy(logits: $0, labels: labels) }
    let x = random([2, 4])
    let expected = (x.softmax() - oneHot(labels, classes: 4)) / 2
    expectClose(g, expected)
  }

  @Test func binaryCrossEntropyValueAndGradient() {
    let targets = T(shape: [3], values: [0, 1, 1])
    #expect(abs(binaryCrossEntropy(logits: T.zeros([3]), targets: targets) - 0.6931471805) < 1e-8)
    #expect(binaryCrossEntropy(logits: T(shape: [2], values: [1000, -1000]),
      targets: T(shape: [2], values: [1, 0])) == 0)
    let x = random([3], low: -3, high: 3)
    let g = gradient(at: x) { binaryCrossEntropy(logits: $0, targets: targets) }
    expectClose(g, (x.sigmoid() - targets) / 3)
  }

  @Test func badLabelsStopTheProgram() async {
    await #expect(processExitsWith: .failure) {
      _ = softmaxCrossEntropy(
        logits: Tensor<Float>.zeros([1, 2]), labels: Tensor<Int32>(shape: [1], values: [2]))
    }
  }
}
