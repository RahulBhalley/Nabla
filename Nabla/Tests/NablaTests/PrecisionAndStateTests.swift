import Foundation
import Nabla
import Testing

private func floats(_ shape: [Int], seed: UInt64 = 1) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: -1, high: 1, using: &generator)
}

private func temporaryFile() -> URL {
  FileManager.default.temporaryDirectory.appending(path: "nabla-\(UUID().uuidString).state")
}

/// The result of `body` on the CPU and on the GPU must agree.
private func compareDevices<Element: FloatingElement>(
  tolerance: Double, _ label: String = "", sourceLocation: SourceLocation = #_sourceLocation,
  _ body: () -> [Tensor<Element>]
) {
  guard Compute.isGPUAvailable else { return }
  let cpu = Compute.$device.withValue(.cpu, operation: body)
  let gpu = Compute.$device.withValue(.gpu, operation: body)
  for (a, b) in zip(cpu, gpu) {
    #expect(a.shape == b.shape, "\(label)", sourceLocation: sourceLocation)
    let close = zip(a.values, b.values).allSatisfy {
      let (x, y) = (Double($0), Double($1))
      return x == y || (x.isNaN && y.isNaN) || abs(x - y) <= tolerance * max(1, abs(x))
    }
    #expect(close, "\(label) \(a.values.prefix(8)) \(b.values.prefix(8))", sourceLocation: sourceLocation)
  }
}

private func slicingOperations<Element: FloatingElement>(_ x: Tensor<Element>) -> [Tensor<Element>] {
  let y = x * 2
  var results: [Tensor<Element>] = []
  for axis in 0..<3 {
    let size = x.shape[axis]
    for range in [0..<size, 1..<size, 0..<1, size - 1..<size, 1..<1] {
      results.append(x.slice(range, axis: axis))
      results.append(
        gradient(at: x) { x in
          let part = x.slice(range, axis: axis)
          return (part * part).sum().item()
        })
    }
    results.append(x.concatenated(with: y, axis: axis))
    let (left, right) = gradient(at: x, y) { a, b in
      let joined = a.concatenated(with: b, axis: axis)
      return (joined * joined).sum().item()
    }
    results += [left, right]
  }
  // Repeats, missing rows, every row once in a new order, and nothing.
  for indices in [[2, 0, 2, 2], [3, 1, 0, 2], [1], []] as [[Int32]] {
    results.append(x.rows(indices))
    results.append(
      gradient(at: x) { x in
        let picked = x.rows(indices)
        return (picked * picked).sum().item()
      })
  }
  return results
}

@Suite struct GPUShapeTests {
  @Test func slicingJoiningAndRowsMatchTheCPU() {
    let x = floats([4, 5, 3])
    compareDevices(tolerance: 1e-5, "Float") { slicingOperations(x) }
    compareDevices(tolerance: 2e-3, "Float16") { slicingOperations(x.cast(to: Float16.self)) }
  }

  @Test func largeRowSelection() {
    let x = floats([500, 37])
    let indices = (0..<2000).map { Int32(($0 * 7919) % 3) }
    compareDevices(tolerance: 2e-3) {
      [x.rows(indices), gradient(at: x) { $0.rows(indices).sum().item() }]
    }
  }

  @Test func rowOutsideTheTensorStopsTheProgram() async {
    await #expect(processExitsWith: .failure) {
      Compute.$device.withValue(.gpu) { _ = Tensor<Float>.zeros([2, 2]).rows([2]) }
    }
  }
}

@Suite struct Float16Tests {
  typealias H = Tensor<Float16>

  @Test func arithmeticAndMathMatchTheCPU() {
    let a = floats([3, 4, 5]).cast(to: Float16.self)
    let b = (floats([4, 1], seed: 2) + Tensor<Float>(3)).cast(to: Float16.self)
    compareDevices(tolerance: 2e-3) {
      [
        a + b, a - b, a * b, a / b, -a, b.exp(), b.log(), b.sqrt(), a.tanh(), a.relu(),
        a.sigmoid(), b.pow(1.5), a * 3, a.transposed(), a.expanded(to: [2, 3, 4, 5]),
        a.sum(axes: [1]), a.mean(axes: [0, 2]), a.max(axis: 2), a.softmax(), a.logSoftmax(axis: 1),
      ]
    }
  }

  @Test(arguments: [(1, 1, 1), (8, 8, 8), (16, 16, 16), (17, 9, 23), (40, 33, 5), (100, 128, 64)])
  func matmulMatchesFloat(shape: (Int, Int, Int)) {
    let (rows, inner, columns) = shape
    let a = floats([2, rows, inner]).cast(to: Float16.self)
    let b = floats([inner, columns], seed: 2).cast(to: Float16.self)
    // Rounding the Float product once is the best any Float16 kernel can do.
    let exact = matmul(a.cast(to: Float.self), b.cast(to: Float.self))
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      let product = Compute.$device.withValue(device) { matmul(a, b) }
      #expect(product.shape == exact.shape)
      #expect(
        zip(product.values, exact.values).allSatisfy {
          abs(Float($0) - $1) <= 2e-3 * max(1, abs($1))
        }, "\(device) \(shape)")
    }
  }

  @Test func gradientsMatchFloat() {
    let a = floats([4, 6])
    let b = floats([6, 3], seed: 2)
    let exact = gradient(at: a, b) { a, b in matmul(a, b).tanh().mean().item() }
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      let half = Compute.$device.withValue(device) {
        gradient(at: a.cast(to: Float16.self), b.cast(to: Float16.self)) { a, b in
          matmul(a, b).tanh().mean().item()
        }
      }
      #expect(zip(half.0.values, exact.0.values).allSatisfy { abs(Float($0) - $1) < 2e-3 })
      #expect(zip(half.1.values, exact.1.values).allSatisfy { abs(Float($0) - $1) < 2e-3 })
    }
  }

  @Test func longReductionsDoNotLosePrecisionOrOverflow() {
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      Compute.$device.withValue(device) {
        let ones = H(shape: [100_000], repeating: 1)
        #expect(ones.mean().item() == 1, "\(device)")
        let g = gradient(at: ones) { $0.mean().item() }
        #expect(abs(Float(g[0]) - 1e-5) < 1e-7, "\(device) \(g[0])")
        // Adding in half precision would stall at 2048.
        #expect(H(shape: [10_000], repeating: 1).sum().item() == 10_000, "\(device)")
      }
    }
  }

  @Test func casting() {
    let x = Tensor<Float>(shape: [4], values: [1.0004, -2, 100_000, .nan])
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      Compute.$device.withValue(device) {
        let half = x.cast(to: Float16.self)
        #expect(half[0] == 1 && half[1] == -2 && half[2] == .infinity && half[3].isNaN, "\(device)")
        #expect(half.cast(to: Float.self)[1] == -2)
        #expect(x.cast(to: Float.self).values.count == 4)
        #expect(x.cast(to: Double.self)[1] == -2)
        let g = gradient(at: Tensor<Float>(shape: [2], values: [1, 2])) {
          $0.cast(to: Float16.self).cast(to: Float.self).sum().item()
        }
        #expect(g.values == [1, 1])
      }
    }
  }
}

@Suite struct OptimizerStateTests {
  typealias Net = Sequential<Dense, Dense>

  func net(seed: UInt64 = 1, hidden: Int = 6) -> Net {
    var generator = SeededGenerator(seed: seed)
    return Sequential(
      Dense(inputs: 4, outputs: hidden, activation: .tanh, using: &generator),
      Dense(inputs: hidden, outputs: 2, using: &generator))
  }

  func loss(_ model: Net) -> Net.TangentVector {
    let x = floats([8, 4], seed: 3)
    return gradient(at: model) { meanSquaredError($0(x), x.slice(0..<2, axis: 1)) }
  }

  @Test func adamResumesExactly() throws {
    let (weights, state) = (temporaryFile(), temporaryFile())
    defer { for url in [weights, state] { try? FileManager.default.removeItem(at: url) } }

    var straight = net()
    var optimizer = Adam(for: straight, learningRate: 0.01, weightDecay: 0.1)
    for step in 0..<10 {
      if step == 5 {
        try straight.saveWeights(to: weights)
        try optimizer.saveState(to: state)
      }
      optimizer.update(&straight, with: loss(straight))
    }

    var resumed = net(seed: 9)
    // Different settings, which the file must replace.
    var restored = Adam(for: resumed, learningRate: 5)
    try resumed.loadWeights(from: weights)
    try restored.loadState(from: state)
    #expect(restored.learningRate == 0.01 && restored.weightDecay == 0.1)
    for _ in 0..<5 { restored.update(&resumed, with: loss(resumed)) }
    #expect(resumed.first.weight == straight.first.weight)
    #expect(resumed.second.bias == straight.second.bias)
  }

  @Test func sgdResumesExactlyIncludingBeforeTheFirstStep() throws {
    let state = temporaryFile()
    defer { try? FileManager.default.removeItem(at: state) }
    var a = net()
    var optimizer = SGD(for: a, learningRate: 0.1, momentum: 0.9)
    try optimizer.saveState(to: state)
    var other = SGD(for: a, learningRate: 1)
    try other.loadState(from: state)
    #expect(other.momentum == 0.9)

    for _ in 0..<3 { optimizer.update(&a, with: loss(a)) }
    try optimizer.saveState(to: state)
    var b = a
    try other.loadState(from: state)
    optimizer.update(&a, with: loss(a))
    other.update(&b, with: loss(b))
    #expect(a.first.weight == b.first.weight)
  }

  @Test func wrongOrDamagedStateIsRejected() throws {
    let state = temporaryFile()
    defer { try? FileManager.default.removeItem(at: state) }
    let model = net()
    var adam = Adam(for: model, learningRate: 0.01)
    try adam.saveState(to: state)

    var sgd = SGD(for: model, learningRate: 0.5)
    #expect(throws: WeightError.wrongOptimizer) { try sgd.loadState(from: state) }
    #expect(sgd.learningRate == 0.5)
    var wider = Adam(for: net(hidden: 7), learningRate: 0.5)
    #expect(throws: WeightError.self) { try wider.loadState(from: state) }
    #expect(wider.learningRate == 0.5)
    var target = model
    #expect(throws: WeightError.notAWeightFile) { try target.loadWeights(from: state) }

    let good = try Data(contentsOf: state)
    for bytes in [Data(), good.prefix(6), good.prefix(40), good.dropLast(), good + Data([1])] {
      try Data(bytes).write(to: state)
      #expect(throws: WeightError.self) { try adam.loadState(from: state) }
    }
    #expect(adam.learningRate == 0.01)
  }

  @Test func layersInAnArraySaveBeforeAndAfterTraining() throws {
    let state = temporaryFile()
    defer { try? FileManager.default.removeItem(at: state) }
    var generator = SeededGenerator(seed: 1)
    var chain = Chain(
      layers: [
        Dense(inputs: 2, outputs: 2, using: &generator),
        Dense(inputs: 2, outputs: 2, using: &generator),
      ], used: 1)
    var optimizer = Adam(for: chain)
    try optimizer.saveState(to: state)
    try optimizer.loadState(from: state)
    // The second layer is unused, so its gradient is zero.
    let g = gradient(at: chain) { $0(floats([3, 2])).sum().item() }
    optimizer.update(&chain, with: g)
    try optimizer.saveState(to: state)
    try optimizer.loadState(from: state)
  }
}

@Suite struct AttentionDropoutTests {
  func block(dropout: Float) -> TransformerBlock {
    var generator = SeededGenerator(seed: 2)
    return TransformerBlock(
      dimensions: 8, heads: 2, causal: true, dropout: dropout, using: &generator)
  }

  @Test func dropsOnlyWhileTraining() {
    let x = floats([2, 5, 8])
    let (plain, dropping) = (block(dropout: 0), block(dropout: 0.5))
    #expect(plain(x) == plain(x, mode: .training))
    #expect(dropping(x) == dropping(x))
    #expect(dropping(x, mode: .training) != dropping(x, mode: .training))
    var generator = SeededGenerator(seed: 2)
    let attention = SelfAttention(dimensions: 8, heads: 2, dropout: 0.5, using: &generator)
    #expect(attention(x, mode: .training) != attention(x))
  }

  @Test func theSameSeedDropsTheSameValuesAndTrains() {
    let x = floats([2, 5, 8])
    #expect(block(dropout: 0.3)(x, mode: .training) == block(dropout: 0.3)(x, mode: .training))
    var model = block(dropout: 0.1)
    var optimizer = Adam(for: model, learningRate: 0.01)
    let before = meanSquaredError(model(x), x * 0.5)
    for _ in 0..<40 {
      let g = gradient(at: model) { meanSquaredError($0(x, mode: .training), x * 0.5) }
      optimizer.update(&model, with: g)
    }
    #expect(meanSquaredError(model(x), x * 0.5) < before * 0.8)
  }
}
