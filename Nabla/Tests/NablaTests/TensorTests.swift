import Nabla
import Testing

@Suite struct TensorTests {
  let m = T(shape: [2, 3], values: [1, 2, 3, 4, 5, 6])

  @Test func knownValues() {
    #expect(m[1, 2] == 6)
    #expect(m.transposed().values == [1, 4, 2, 5, 3, 6])
    #expect(matmul(m, m.transposed()).values == [14, 32, 32, 77])
    #expect(m.sum(axes: [0]).values == [5, 7, 9])
    #expect(m.mean(axes: [1]).values == [2, 5])
    #expect(m.sum().shape == [])
    #expect(m.max(axis: 1).values == [3, 6])
    #expect(m.argmax(axis: 0).values == [1, 1, 1])
    #expect(m.slice(1..<3, axis: 1).values == [2, 3, 5, 6])
    #expect(m.concatenated(with: m, axis: 1).values == [1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6])
    #expect((m + T(shape: [3], values: [10, 20, 30])).values == [11, 22, 33, 14, 25, 36])
    #expect(T.arange(3).values == [0, 1, 2])
  }

  @Test func emptyTensors() {
    let empty = T.zeros([0, 3])
    #expect(empty.count == 0)
    #expect(empty.sum().item() == 0)
    #expect(empty.sum(axes: [0]).values == [0, 0, 0])
    #expect((empty + T.ones([3])).shape == [0, 3])
    #expect(matmul(empty, T.ones([3, 2])).shape == [0, 2])
    #expect(gradient(at: empty) { $0.exp().sum().item() }.shape == [0, 3])
  }

  @Test func softmaxStaysFiniteForLargeInputs() {
    let s = Tensor<Float>(shape: [2], values: [1000, 1001]).softmax()
    #expect(s.values.allSatisfy { $0.isFinite })
    #expect(abs(s.values.reduce(0, +) - 1) < 1e-6)
  }

  @Test func seedsRepeat() {
    var a = SeededGenerator(seed: 7)
    var b = SeededGenerator(seed: 7)
    var c = SeededGenerator(seed: 8)
    let x = Tensor<Float>.randomNormal([1000], using: &a)
    #expect(x == Tensor<Float>.randomNormal([1000], using: &b))
    #expect(x != Tensor<Float>.randomNormal([1000], using: &c))
    let mean = x.values.reduce(0, +) / 1000
    let variance = x.values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / 1000
    #expect(abs(mean) < 0.1)
    #expect(abs(variance - 1) < 0.15)
  }

  @Test func wrongShapesStopTheProgram() async {
    await #expect(processExitsWith: .failure) { _ = Tensor<Float>.ones([2]) + Tensor<Float>.ones([3]) }
    await #expect(processExitsWith: .failure) {
      _ = matmul(Tensor<Float>.ones([2, 3]), Tensor<Float>.ones([2, 3]))
    }
    await #expect(processExitsWith: .failure) { _ = Tensor<Float>(shape: [2], values: [1]) }
  }
}
