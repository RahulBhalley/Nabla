import Nabla
import Testing

/// Small whole numbers, so every kernel must give exactly the same result.
private func integers(_ shape: [Int], seed: UInt64) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  let uniform = Tensor<Float>.randomUniform(shape, low: -3, high: 4, using: &generator)
  return Tensor(shape: shape, values: uniform.values.map { $0.rounded(.down) })
}

/// The textbook triple loop.
private func reference(_ a: Tensor<Float>, _ b: Tensor<Float>) -> [Float] {
  let (rows, inner, columns) = (a.shape[a.rank - 2], a.shape[a.rank - 1], b.shape[b.rank - 1])
  let batches = a.shape.dropLast(2).reduce(1, *)
  var result = [Float](repeating: 0, count: batches * rows * columns)
  for n in 0..<batches {
    for i in 0..<rows {
      for j in 0..<columns {
        for k in 0..<inner {
          result[(n * rows + i) * columns + j] +=
            a.values[(n * rows + i) * inner + k] * b.values[(n * inner + k) * columns + j]
        }
      }
    }
  }
  return result
}

// Sizes on both sides of every tile edge: CPU 4x16 tiles and 256 inner blocks, GPU 16x16 and 8.
private let shapes: [(batch: [Int], rows: Int, inner: Int, columns: Int)] = [
  ([], 1, 1, 1), ([], 3, 5, 7), ([], 4, 8, 16), ([], 5, 9, 17), ([], 8, 8, 8),
  ([], 15, 7, 31), ([], 16, 16, 16), ([], 17, 33, 15), ([], 31, 257, 33), ([], 2, 600, 3),
  ([], 128, 300, 100), ([], 1, 784, 128), ([], 100, 1, 100), ([3], 9, 10, 11), ([2, 2], 17, 8, 5),
  ([], 0, 4, 4), ([], 4, 0, 4), ([], 4, 4, 0), ([0], 2, 2, 2),
]

@Suite struct BackendTests {
  @Test(arguments: [Device.cpu, .gpu, .automatic])
  func matrixProductsAreExact(device: Device) {
    if device == .gpu && !Compute.isGPUAvailable { return }
    Compute.$device.withValue(device) {
      for shape in shapes {
        let a = integers(shape.batch + [shape.rows, shape.inner], seed: 1)
        let b = integers(shape.batch + [shape.inner, shape.columns], seed: 2)
        let product = matmul(a, b)
        #expect(product.shape == shape.batch + [shape.rows, shape.columns])
        #expect(product.values == reference(a, b), "\(device) \(shape)")
      }
    }
  }

  @Test func largeProductsAgreeAcrossDevices() {
    guard Compute.isGPUAvailable else { return }
    // Above the automatic GPU threshold.
    let a = integers([800, 800], seed: 3)
    let b = integers([800, 800], seed: 4)
    let cpu = Compute.$device.withValue(.cpu) { matmul(a, b) }
    #expect(Compute.$device.withValue(.gpu) { matmul(a, b) } == cpu)
    #expect(matmul(a, b) == cpu)
  }

  @Test func gradientsAgreeAcrossDevices() {
    guard Compute.isGPUAvailable else { return }
    let a = integers([33, 20], seed: 5)
    let b = integers([20, 18], seed: 6)
    func gradients(_ device: Device) -> (Tensor<Float>, Tensor<Float>) {
      Compute.$device.withValue(device) {
        gradient(at: a, b) { matmul($0, $1).sum().item() }
      }
    }
    let (cpu, gpu) = (gradients(.cpu), gradients(.gpu))
    #expect(cpu.0 == gpu.0)
    #expect(cpu.1 == gpu.1)
  }

  @Test func concurrentCallsShareTheGPU() async {
    guard Compute.isGPUAvailable else { return }
    let a = integers([64, 64], seed: 7)
    let expected = reference(a, a)
    await withTaskGroup(of: Bool.self) { group in
      for _ in 0..<32 {
        group.addTask { Compute.$device.withValue(.gpu) { matmul(a, a).values == expected } }
      }
      for await same in group { #expect(same) }
    }
  }
}
