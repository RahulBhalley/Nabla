import Foundation
import Nabla
import Testing

private func floats(_ shape: [Int], seed: UInt64 = 1) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: -1, high: 1, using: &generator)
}

/// The mean and variance of the elements `pick` selects.
private func moments(_ values: [Float]) -> (Float, Float) {
  let mean = values.reduce(0, +) / Float(values.count)
  return (mean, values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count))
}

@Suite struct NormalizationTests {
  @Test(arguments: [[6, 3], [6, 5, 3], [4, 3, 5, 3], [2, 2, 3, 4, 3]])
  func batchNormTrainsThenUsesRecordedStatistics(shape: [Int]) {
    var layer = BatchNorm(channels: 3, momentum: 1)
    let x = floats(shape) * Tensor(3) + Tensor(5)
    let y = layer(x, mode: .training)
    for c in 0..<3 {
      let (mean, variance) = moments(stride(from: c, to: y.count, by: 3).map { y.values[$0] })
      #expect(abs(mean) < 1e-5 && abs(variance - 1) < 1e-3)
    }
    // With momentum 1 the record is this batch: its mean and unbiased variance.
    let n = x.count / 3
    for c in 0..<3 {
      let (mean, variance) = moments(stride(from: c, to: x.count, by: 3).map { x.values[$0] })
      #expect(abs(layer.statistics.mean[c] - mean) < 1e-4)
      #expect(abs(layer.statistics.variance[c] - variance * Float(n) / Float(n - 1)) < 1e-3)
    }
    // Inference does not change the record, and matches it.
    let before = layer.statistics.mean.values
    let z = layer(x)
    #expect(layer.statistics.mean.values == before)
    let first = (x.values[0] - before[0]) / (layer.statistics.variance[0] + 1e-5).squareRoot()
    #expect(abs(z.values[0] - first) < 1e-4)
    layer.scale = Tensor(shape: [3], values: [2, 3, 4])
    checkLayerGradient(floats(shape)) { layer($0, mode: .training) }
    checkLayerGradient(floats(shape)) { layer($0) }
  }

  @Test func batchNormMovesSlowlyAndSurvivesSaving() throws {
    var generator = SeededGenerator(seed: 2)
    let model = Sequential(
      Dense(inputs: 4, outputs: 3, using: &generator), BatchNorm(channels: 3))
    let x = floats([8, 4]) + Tensor(2)
    for _ in 0..<5 { _ = model(x, mode: .training) }
    let output = model(x)
    let url = URL(fileURLWithPath: NSTemporaryDirectory())
      .appendingPathComponent("nabla-bn-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: url) }
    try model.saveWeights(to: url)
    var other = SeededGenerator(seed: 9)
    var loaded = Sequential(
      Dense(inputs: 4, outputs: 3, using: &other), BatchNorm(channels: 3))
    #expect(loaded(x) != output)
    try loaded.loadWeights(from: url)
    #expect(loaded(x) == output)
    #expect(loaded.second.statistics.mean.values == model.second.statistics.mean.values)
    // A model without the statistics must be refused.
    var plain = Dense(inputs: 4, outputs: 3, using: &other)
    #expect(throws: WeightError.self) { try plain.loadWeights(from: url) }
  }

  @Test func groupAndInstanceNorm() {
    let x = floats([2, 3, 4, 6])
    let y = GroupNorm(groups: 2, channels: 6)(x)
    for b in 0..<2 {
      for g in 0..<2 {
        var values: [Float] = []
        for i in 0..<3 { for j in 0..<4 { for c in 0..<3 { values.append(y[b, i, j, g * 3 + c]) } } }
        let (mean, variance) = moments(values)
        #expect(abs(mean) < 1e-5 && abs(variance - 1) < 1e-3)
      }
    }
    let z = InstanceNorm()(x)
    let perChannel = GroupNorm(groups: 6, channels: 6)(x)
    #expect(zip(z.values, perChannel.values).allSatisfy { abs($0 - $1) < 1e-5 })
    checkLayerGradient(floats([2, 3, 4])) { GroupNorm(groups: 2, channels: 4)($0) }
    checkLayerGradient(floats([2, 5, 3])) { InstanceNorm()($0) }
  }

  @Test func rmsAndLocalResponseNorm() {
    let x = Tensor<Float>(shape: [1, 4], values: [1, 2, 3, 4])
    let rms = RMSNorm(dimensions: 4)(x)
    let root = Float(7.5 + 1e-5).squareRoot()
    #expect(zip(rms.values, x.values).allSatisfy { abs($0 - $1 / root) < 1e-6 })
    // Window of 3 is one before to one after; window of 2 is one before.
    for (size, sums) in [(3, [5, 14, 29, 25]), (2, [1, 5, 13, 25]), (1, [1, 4, 9, 16])] {
      let y = LocalResponseNorm(size: size, alpha: 1, beta: 0.75, k: 2)(x)
      for i in 0..<4 {
        let want = x[0, i] / powf(2 + Float(sums[i]) / Float(size), 0.75)
        #expect(abs(y[0, i] - want) < 1e-5, "size \(size), channel \(i)")
      }
    }
    checkLayerGradient(floats([2, 3, 5])) { RMSNorm(dimensions: 5)($0) }
    checkLayerGradient(floats([2, 3, 5])) { LocalResponseNorm(size: 3, alpha: 1)($0) }
  }
}
