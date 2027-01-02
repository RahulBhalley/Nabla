import Foundation
import Nabla
import Testing
import _Differentiation

@Suite struct AdadeltaTests {
  @Test func restoredStateContinuesExactly() throws {
    var generator = SeededGenerator(seed: 3)
    var layer = Dense(inputs: 2, outputs: 2, using: &generator)
    var optimizer = Adadelta(for: layer, learningRate: 0.5)
    let input = Tensor<Float>.randomNormal([4, 2], using: &generator)
    func step(_ layer: inout Dense, _ optimizer: inout Adadelta<Dense>) {
      optimizer.update(&layer, with: gradient(at: layer) { $0(input).sum().item() })
    }
    step(&layer, &optimizer)
    let url = URL.temporaryDirectory.appending(path: "adadelta-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: url) }
    try optimizer.saveState(to: url)
    var (copy, restored) = (layer, Adadelta(for: layer))
    try restored.loadState(from: url)
    step(&layer, &optimizer)
    step(&copy, &restored)
    #expect(layer.weight.values == copy.weight.values)
  }

  /// Two steps against PyTorch's formulas written out for one number.
  @Test func followsTheFormulas() {
    var generator = SeededGenerator(seed: 1)
    var layer = Dense(inputs: 1, outputs: 1, using: &generator)
    var optimizer = Adadelta(for: layer, learningRate: 0.5, weightDecay: 0.1)
    var (weight, square, change) = (layer.weight.values[0], Float(0), Float(0))
    for _ in 0..<2 {
      let gradient = gradient(at: layer) { $0(Tensor(shape: [1, 1], values: [3])).sum().item() }
      optimizer.update(&layer, with: gradient)
      let g = 3 + 0.1 * weight
      square = 0.9 * square + 0.1 * g * g
      let step = (change + 1e-6).squareRoot() / (square + 1e-6).squareRoot() * g
      change = 0.9 * change + 0.1 * step * step
      weight -= 0.5 * step
      #expect(abs(layer.weight.values[0] - weight) < 1e-6)
    }
  }
}

@Suite struct TrailingBroadcastTests {
  /// Operands that repeat along leading axes are read in place on the GPU.
  @Test func matchesTheCPU() {
    var generator = SeededGenerator(seed: 2)
    let big = Tensor<Float>.randomNormal([5, 4, 3, 2], using: &generator)
    for shape in [[2], [3, 2], [1, 1, 3, 2], [4, 3, 2], [1], [4, 1, 1], [1, 4, 3, 1]] {
      let small = Tensor<Float>.randomNormal(shape, using: &generator)
      func results() -> [[Float]] {
        [(big - small).values, (small / big).values, big.maximum(small).values]
      }
      let cpu = Compute.$device.withValue(.cpu) { results() }
      let gpu = Compute.$device.withValue(.gpu) { results() }
      #expect(cpu == gpu, "\\(shape)")
    }
  }
}
