import Nabla
import Testing

private func values(_ shape: [Int], seed: UInt64, low: Double = -2, high: Double = 2) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: low, high: high, using: &generator)
}

private func on(_ device: Device, _ body: () -> Tensor<Float>) -> Tensor<Float> {
  Compute.$device.withValue(device, operation: body)
}

private func expectSame(
  _ name: String, tolerance: Float = 1e-5, sourceLocation: SourceLocation = #_sourceLocation,
  _ body: () -> Tensor<Float>
) {
  let cpu = on(.cpu, body)
  let gpu = on(.gpu, body)
  #expect(cpu.shape == gpu.shape, "\(name)", sourceLocation: sourceLocation)
  let different = zip(cpu.values, gpu.values).filter { a, b in
    !(a == b || (a.isNaN && b.isNaN) || abs(a - b) <= tolerance * max(1, abs(a)))
  }
  #expect(different.isEmpty, "\(name): \(different.prefix(3))", sourceLocation: sourceLocation)
}

@Suite(.enabled(if: Compute.isGPUAvailable)) struct GPUStorageTests {
  let x = values([7, 13], seed: 1)
  let positive = values([7, 13], seed: 2, low: 0.1, high: 3)

  @Test func elementwise() {
    expectSame("negate") { -x }
    expectSame("exp") { x.exp() }
    expectSame("log") { positive.log() }
    expectSame("sqrt") { positive.sqrt() }
    expectSame("tanh") { x.tanh() }
    expectSame("relu") { x.relu() }
    expectSame("sigmoid") { x.sigmoid() }
    expectSame("pow") { positive.pow(2.5) }
    expectSame("scale") { x * 3 }
    expectSame("divide") { x / 3 }
  }

  @Test(arguments: [
    ([7, 13], [7, 13]), ([7, 13], [13]), ([13], [7, 13]), ([7, 1], [1, 13]), ([], [7, 13]),
    ([7, 13], [1]), ([2, 1, 3, 1, 2, 1, 1, 2], [1, 4, 1, 2, 1, 3, 2, 1]),
  ])
  func broadcasting(shapes: ([Int], [Int])) {
    let a = values(shapes.0, seed: 3)
    let b = values(shapes.1, seed: 4, low: 0.5, high: 2)
    expectSame("add") { a + b }
    expectSame("subtract") { a - b }
    expectSame("multiply") { a * b }
    expectSame("divide") { a / b }
  }

  @Test func shapesAndTransposes() {
    let cube = values([3, 4, 5], seed: 5)
    expectSame("expanded") { cube.expanded(to: [2, 3, 4, 5]) }
    expectSame("transposed") { cube.transposed() }
    expectSame("permuted") { cube.transposed([1, 2, 0]) }
    expectSame("reshaped") { (cube * 2).reshaped(to: [12, 5]) }
    expectSame("sliced") { (cube * 2).slice(1..<3, axis: 1) }
    expectSame("rows") { (cube * 2).rows([2, 0, 2]) }
  }

  // Sizes around the 256 element chunks, including three levels of them.
  @Test(arguments: [1, 255, 256, 257, 1000, 70_000])
  func reductions(size: Int) {
    let a = values([3, size, 2], seed: 6)
    expectSame("sum middle", tolerance: 1e-3) { a.sum(axes: [1]) }
    expectSame("sum all", tolerance: 1e-2) { a.sum() }
    expectSame("sum two", tolerance: 1e-3) { a.sum(axes: [0, 2], keepDimensions: true) }
    expectSame("mean", tolerance: 1e-3) { a.mean(axes: [1]) }
    expectSame("max") { a.max(axis: 1) }
  }

  @Test func nanAndInfinitySurvive() {
    let odd = Tensor<Float>(shape: [2, 3], values: [1, .nan, 3, -.infinity, 0, .infinity])
    expectSame("max") { odd.max(axis: 1) }
    expectSame("sum") { odd.sum(axes: [1]) }
    expectSame("exp") { odd.exp() }
    expectSame("add") { odd + odd }
  }

  @Test func softmaxAndEmpty() {
    expectSame("softmax") { x.softmax() }
    expectSame("logSoftmax") { (x * 100).logSoftmax(axis: 0) }
    expectSame("empty add") { Tensor<Float>.zeros([0, 3]) + Tensor<Float>.ones([3]) }
    expectSame("empty sum") { Tensor<Float>.zeros([0, 3]).sum(axes: [0]) }
  }

  @Test func longChainsRunWithoutBeingRead() {
    // Far more dispatches than one command buffer, with nothing read until the end.
    let result = on(.gpu) {
      var a = Tensor<Float>.zeros([100])
      for _ in 0..<1000 { a = a + Tensor<Float>.ones([100]) }
      return a
    }
    #expect(result.values == [Float](repeating: 1000, count: 100))
  }

  @Test func resultsStayUsableAfterTheDeviceChanges() {
    let gpu = on(.gpu) { x * 2 }
    let sum = on(.cpu) { gpu + gpu }
    #expect(sum == x * 4)
    #expect(gpu.reshaped(to: [91]).values == (x * 2).values)
  }

  @Test func tensorsAreSharedAcrossTasks() async {
    let shared = on(.gpu) { matmul(x, x.transposed()) }
    let expected = on(.cpu) { matmul(x, x.transposed()) }.values
    await withTaskGroup(of: Bool.self) { group in
      for _ in 0..<32 {
        group.addTask {
          zip(shared.values, expected).allSatisfy { abs($0 - $1) < 1e-3 }
        }
      }
      for await same in group { #expect(same) }
    }
  }

  @Test func trainingMatchesTheCPU() {
    func train(_ device: Device) -> [Float] {
      Compute.$device.withValue(device) {
        var generator = SeededGenerator(seed: 11)
        var model = Sequential(
          Dense(inputs: 6, outputs: 16, activation: .relu, using: &generator),
          Dense(inputs: 16, outputs: 4, using: &generator))
        var optimizer = Adam(for: model, learningRate: 0.01, weightDecay: 0.01)
        let inputs = values([32, 6], seed: 12)
        let labels = Tensor<Int32>(shape: [32], values: (0..<32).map { Int32($0 % 4) })
        var losses: [Float] = []
        for _ in 0..<30 {
          let (loss, gradient) = valueWithGradient(at: model) {
            softmaxCrossEntropy(logits: $0(inputs, mode: .training), labels: labels)
          }
          optimizer.update(&model, with: gradient)
          losses.append(loss)
        }
        return losses
      }
    }
    let (cpu, gpu) = (train(.cpu), train(.gpu))
    #expect(cpu.last! < cpu.first! * 0.85, "\(cpu.first!) to \(cpu.last!)")
    #expect(zip(cpu, gpu).allSatisfy { abs($0 - $1) < 1e-3 }, "\(cpu) \(gpu)")
  }
}
