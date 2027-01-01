import Darwin
import Foundation
import Nabla
import Testing

private func floats(_ shape: [Int], seed: UInt64 = 1) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: -1, high: 1, using: &generator)
}

private func temporaryFile() -> URL {
  FileManager.default.temporaryDirectory.appending(path: "nabla-\(UUID().uuidString).weights")
}

@Suite struct DataTests {
  let data = LabeledDataset(
    inputs: Tensor<Float>.arange(10).reshaped(to: [5, 2]),
    labels: Tensor<Int32>(shape: [5], values: [0, 1, 2, 3, 4]))

  @Test func batchesCoverEveryExampleOnceAndKeepPairs() {
    var loader = DataLoader(data, batchSize: 2, seed: 3)
    for _ in 0..<3 {
      let batches = Array(loader.epoch())
      #expect(batches.map(\.labels.count) == [2, 2, 1])
      #expect(batches.flatMap(\.labels.values).sorted() == [0, 1, 2, 3, 4])
      for batch in batches {
        for (row, label) in batch.labels.values.enumerated() {
          #expect(batch.inputs[row, 0] == Float(label * 2))
        }
      }
    }
  }

  @Test func orderOptions() {
    var plain = DataLoader(data, batchSize: 2, shuffle: false, dropLast: true)
    #expect(plain.epoch().flatMap(\.labels.values) == [0, 1, 2, 3])
    var a = DataLoader(data, batchSize: 5, seed: 9)
    var b = DataLoader(data, batchSize: 5, seed: 9)
    #expect(a.epoch().flatMap(\.labels.values) == b.epoch().flatMap(\.labels.values))
    var large = DataLoader(data, batchSize: 100)
    #expect(large.epoch().count == 1)
  }
}

@Suite struct SerializationTests {
  func model(seed: UInt64, hidden: Int = 4) -> Sequential<Dense, Dense> {
    var generator = SeededGenerator(seed: seed)
    return Sequential(
      Dense(inputs: 3, outputs: hidden, activation: .tanh, using: &generator),
      Dense(inputs: hidden, outputs: 2, using: &generator))
  }

  @Test func savedWeightsReproduceTheOutputExactly() throws {
    let url = temporaryFile()
    defer { try? FileManager.default.removeItem(at: url) }
    let original = model(seed: 1)
    var copy = model(seed: 2)
    let x = floats([5, 3])
    #expect(copy(x) != original(x))
    try original.saveWeights(to: url)
    try copy.loadWeights(from: url)
    #expect(copy(x) == original(x))
  }

  @Test func arraysOfLayersRoundTrip() throws {
    let url = temporaryFile()
    defer { try? FileManager.default.removeItem(at: url) }
    var generator = SeededGenerator(seed: 1)
    let original = Chain(
      layers: [Dense(inputs: 2, outputs: 2, using: &generator), Dense(inputs: 2, outputs: 2, using: &generator)],
      used: 2)
    var copy = Chain(
      layers: [Dense(inputs: 2, outputs: 2, using: &generator), Dense(inputs: 2, outputs: 2, using: &generator)],
      used: 2)
    try original.saveWeights(to: url)
    try copy.loadWeights(from: url)
    #expect(copy(floats([3, 2])) == original(floats([3, 2])))
  }

  @Test func badFilesAreRejectedAndLeaveTheModelAlone() throws {
    let url = temporaryFile()
    defer { try? FileManager.default.removeItem(at: url) }
    try model(seed: 1).saveWeights(to: url)
    let good = try Data(contentsOf: url)

    var target = model(seed: 2, hidden: 5)
    let before = target.first.weight
    #expect(throws: WeightError.wrongShape(index: 0, file: [3, 4], model: [3, 5])) {
      try target.loadWeights(from: url)
    }
    var single = Weights(w: floats([2]))
    #expect(throws: WeightError.wrongTensorCount(file: 4, model: 1)) {
      try single.loadWeights(from: url)
    }

    var same = model(seed: 2)
    let sameBefore = same.first.weight
    var damaged = [Data(), Data("hello".utf8), good.dropLast(), good + Data([0])]
    for length in [4, 12, 20, 30, good.count / 2] { damaged.append(good.prefix(length)) }
    var huge = good
    huge.replaceSubrange(12..<20, with: [UInt8](repeating: 255, count: 8))
    damaged.append(huge)
    for bytes in damaged {
      try bytes.write(to: url)
      #expect(throws: WeightError.self) { try same.loadWeights(from: url) }
    }
    #expect(target.first.weight == before)
    #expect(same.first.weight == sameBefore)
  }
}

/// Convolution written out as plain loops.
private func referenceConvolution(
  _ x: Tensor<Float>, _ weight: Tensor<Float>, size: Int, stride: Int, padding: Int
) -> [Float] {
  let (batch, height, width, channels) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
  let rows = (height + 2 * padding - size) / stride + 1
  let columns = (width + 2 * padding - size) / stride + 1
  var result: [Float] = []
  for b in 0..<batch {
    for row in 0..<rows {
      for column in 0..<columns {
        for out in 0..<weight.shape[1] {
          var sum: Float = 0
          for i in 0..<size {
            for j in 0..<size {
              let (y, z) = (row * stride + i - padding, column * stride + j - padding)
              if y < 0 || y >= height || z < 0 || z >= width { continue }
              for c in 0..<channels {
                sum += x[b, y, z, c] * weight[(i * size + j) * channels + c, out]
              }
            }
          }
          result.append(sum)
        }
      }
    }
  }
  return result
}

@Suite struct ConvolutionTests {
  static let settings = [(3, 1, 0), (3, 1, 1), (2, 2, 0), (3, 2, 1), (1, 1, 0), (4, 3, 2)]

  @Test(arguments: [Device.cpu, .gpu], settings)
  func matchesPlainLoops(device: Device, setting: (Int, Int, Int)) {
    if device == .gpu && !Compute.isGPUAvailable { return }
    let (size, stride, padding) = setting
    var generator = SeededGenerator(seed: 4)
    let layer = Conv2D(
      inputs: 2, outputs: 3, size: size, stride: stride, padding: padding, using: &generator)
    let x = floats([2, 7, 6, 2])
    let output = Compute.$device.withValue(device) { layer(x) }
    let expected = referenceConvolution(x, layer.weight, size: size, stride: stride, padding: padding)
    #expect(output.count == expected.count)
    #expect(zip(output.values, expected).allSatisfy { abs($0 - $1) < 1e-4 }, "\(device) \(setting)")
  }

  @Test(arguments: settings)
  func patchGradient(setting: (Int, Int, Int)) {
    let (size, stride, padding) = setting
    checkGradient(random([2, 5, 4, 2])) {
      $0.patches(height: size, width: size, stride: stride, padding: padding)
    }
  }

  @Test(arguments: settings)
  func gradientsAgreeAcrossDevices(setting: (Int, Int, Int)) {
    guard Compute.isGPUAvailable else { return }
    let (size, stride, padding) = setting
    var generator = SeededGenerator(seed: 4)
    let layer = Conv2D(
      inputs: 2, outputs: 3, size: size, stride: stride, padding: padding, using: &generator)
    let x = floats([2, 7, 6, 2])
    func gradients(_ device: Device) -> [[Float]] {
      Compute.$device.withValue(device) {
        let (g, input) = gradient(at: layer, x) { model, x in
          let y = model(x)
          return (y * y).sum().item()
        }
        return [g.weight.values, g.bias.values, input.values]
      }
    }
    for (cpu, gpu) in zip(gradients(.cpu), gradients(.gpu)) {
      #expect(cpu.count == gpu.count)
      #expect(zip(cpu, gpu).allSatisfy { abs($0 - $1) < 1e-3 * max(1, abs($0)) }, "\(setting)")
    }
  }

  @Test func maxPooling() {
    let x = T.arange(16).reshaped(to: [1, 4, 4, 1])
    #expect(x.maxPool2d(size: 2).values == [5, 7, 13, 15])
    #expect(x.maxPool2d(size: 2, stride: 1).shape == [1, 3, 3, 1])
    checkGradient(random([2, 4, 4, 3])) { $0.maxPool2d(size: 2) }
  }

  @Test func windowTooLargeStopsTheProgram() async {
    await #expect(processExitsWith: .failure) {
      _ = Tensor<Float>.zeros([1, 2, 2, 1]).patches(height: 3, width: 3)
    }
  }
}

@Suite struct AttentionTests {
  @Test func causalAttentionCannotSeeTheFuture() {
    var generator = SeededGenerator(seed: 2)
    let block = TransformerBlock(dimensions: 8, heads: 2, causal: true, using: &generator)
    let x = floats([2, 5, 8])
    var changed = x.values
    // Change the last token of the first sequence only.
    for d in 0..<8 { changed[4 * 8 + d] += 1 }
    let a = block(x)
    let b = block(Tensor(shape: x.shape, values: changed))
    #expect(a.shape == [2, 5, 8])
    for i in 0..<a.count {
      let isChangedToken = i >= 4 * 8 && i < 5 * 8
      if !isChangedToken { #expect(abs(a.values[i] - b.values[i]) < 1e-5, "element \(i)") }
    }
    #expect((32..<40).contains { abs(a.values[$0] - b.values[$0]) > 1e-3 })
  }

  @Test func withoutTheMaskEveryTokenSeesEveryOther() {
    var generator = SeededGenerator(seed: 2)
    let attention = SelfAttention(dimensions: 8, heads: 2, using: &generator)
    let x = floats([1, 5, 8])
    var changed = x.values
    for d in 0..<8 { changed[4 * 8 + d] += 1 }
    let difference = attention(Tensor(shape: x.shape, values: changed)) - attention(x)
    #expect((0..<8).contains { abs(difference.values[$0]) > 1e-4 })
  }

  @Test func gradientMatchesFiniteDifferences() {
    var generator = SeededGenerator(seed: 2)
    let block = TransformerBlock(dimensions: 4, heads: 2, causal: true, using: &generator)
    let x = floats([1, 3, 4])
    let weights = floats([1, 3, 4], seed: 8)
    let analytic = gradient(at: x) { (block($0) * weights).sum().item() }
    for i in 0..<x.count {
      var plus = x.values
      var minus = x.values
      plus[i] += 1e-2
      minus[i] -= 1e-2
      let numeric =
        ((block(Tensor(shape: x.shape, values: plus)) * weights).sum().item()
          - (block(Tensor(shape: x.shape, values: minus)) * weights).sum().item()) / 2e-2
      #expect(abs(analytic.values[i] - numeric) < 2e-2, "\(i): \(analytic.values[i]) \(numeric)")
    }
  }

  @Test func blockTrainsTheSameOnBothDevices() {
    guard Compute.isGPUAvailable else { return }
    func train(_ device: Device) -> [Float] {
      Compute.$device.withValue(device) {
        var generator = SeededGenerator(seed: 2)
        var block = TransformerBlock(dimensions: 8, heads: 2, causal: true, using: &generator)
        var optimizer = Adam(for: block, learningRate: 0.01)
        let x = floats([3, 4, 8])
        return (0..<15).map { _ in
          let (loss, g) = valueWithGradient(at: block) { meanSquaredError($0(x), x * 0.5) }
          optimizer.update(&block, with: g)
          return loss
        }
      }
    }
    let (cpu, gpu) = (train(.cpu), train(.gpu))
    #expect(cpu.last! < cpu.first!)
    #expect(zip(cpu, gpu).allSatisfy { abs($0 - $1) < 1e-3 }, "\(cpu) \(gpu)")
  }
}

private func footprint() -> Int {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(
    MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
  _ = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
    }
  }
  return Int(info.phys_footprint)
}

@Suite struct MemoryTests {
  /// A training loop in a command line program never drains an autorelease pool on its own.
  @Test func longGPULoopsReleaseTheirBuffers() {
    guard Compute.isGPUAvailable else { return }
    Compute.$device.withValue(.gpu) {
      let values = [Float](repeating: 1, count: 100_000)
      let before = footprint()
      for i in 0..<3000 {
        // A fresh upload, a queued kernel and a read back, as in a training step.
        let y = Tensor(shape: [values.count], values: values) * 2
        let first = y[0]
        if i % 1000 == 0 { #expect(first == 2) }
      }
      Compute.synchronize()
      // Leaked buffers would be well over 1 GB.
      #expect(footprint() - before < 500_000_000)
    }
  }
}
