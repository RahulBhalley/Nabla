import Nabla
import Testing

@Suite struct GradientTests {
  @Test(arguments: [
    ([2, 3], [2, 3]), ([2, 3], [3]), ([3], [2, 3]), ([2, 1], [1, 3]), ([], [2, 2]), ([2, 2], []),
  ])
  func arithmetic(shapes: ([Int], [Int])) {
    let a = random(shapes.0, seed: 2, low: 0.5, high: 2)
    let b = random(shapes.1, seed: 3, low: 0.5, high: 2)
    checkGradient(a, b) { $0 + $1 }
    checkGradient(a, b) { $0 - $1 }
    checkGradient(a, b) { $0 * $1 }
    checkGradient(a, b) { $0 / $1 }
  }

  @Test func scalarOperandsAndNegation() {
    let x = random([2, 3], low: 0.5, high: 2)
    checkGradient(x) { $0 * 3 }
    checkGradient(x) { $0 / 3 }
    checkGradient(x) { -$0 }
    let s = gradient(at: x, 3) { ($0 * $1).sum().item() }
    #expect(abs(s.1 - x.values.reduce(0, +)) < 1e-9)
    let d = gradient(at: x, 2) { ($0 / $1).sum().item() }
    #expect(abs(d.1 + x.values.reduce(0, +) / 4) < 1e-9)
  }

  @Test func elementwise() {
    let positive = random([2, 3], low: 0.5, high: 2)
    let signed = random([2, 3], seed: 4, low: -2, high: 2)
    checkGradient(signed) { $0.exp() }
    checkGradient(positive) { $0.log() }
    checkGradient(positive) { $0.sqrt() }
    checkGradient(signed) { $0.tanh() }
    checkGradient(signed) { $0.relu() }
    checkGradient(signed) { $0.sigmoid() }
    checkGradient(positive) { $0.pow(2.5) }
  }

  @Test func shapes() {
    let x = random([2, 3, 4])
    checkGradient(x) { $0.reshaped(to: [4, 6]) }
    checkGradient(x) { $0.transposed() }
    checkGradient(x) { $0.transposed([1, 2, 0]) }
    checkGradient(x) { $0.expanded(to: [5, 2, 3, 4]) }
    checkGradient(x) { $0.slice(1..<3, axis: 1) }
    checkGradient(x) { $0.slice(0..<2, axis: -1) }
    checkGradient(x, random([2, 1, 4], seed: 5)) { $0.concatenated(with: $1, axis: 1) }
    checkGradient(x, random([2, 3, 2], seed: 5)) { $0.concatenated(with: $1, axis: -1) }
  }

  @Test func reductions() {
    let x = random([2, 3, 4])
    checkGradient(x) { $0.sum() }
    checkGradient(x) { $0.sum(axes: [1]) }
    checkGradient(x) { $0.sum(axes: [0, -1], keepDimensions: true) }
    checkGradient(x) { $0.mean() }
    checkGradient(x) { $0.mean(axes: [2]) }
    checkGradient(x) { $0.max(axis: 0) }
    checkGradient(x) { $0.max(axis: -1) }
  }

  @Test func matrixProducts() {
    checkGradient(random([2, 3]), random([3, 4], seed: 2)) { matmul($0, $1) }
    checkGradient(random([2, 2, 3]), random([3, 4], seed: 2)) { matmul($0, $1) }
    checkGradient(random([2, 1, 2, 3]), random([3, 3, 4], seed: 2)) { matmul($0, $1) }
  }

  @Test func softmaxFamily() {
    let x = random([3, 4], low: -3, high: 3)
    checkGradient(x) { $0.softmax() }
    checkGradient(x) { $0.softmax(axis: 0) }
    checkGradient(x) { $0.logSoftmax() }
    checkGradient(x) { $0.logSoftmax(axis: 0) }
  }

  @Test func meanSquaredErrorBothSides() {
    let (a, b) = (random([3, 2]), random([3, 2], seed: 2))
    let (da, db) = gradient(at: a, b) { meanSquaredError($0, $1) }
    expectClose(da, (a - b) / 3)
    expectClose(db, (b - a) / 3)
  }

  @Test func repeatedUseAccumulates() {
    let x = random([4])
    expectClose(gradient(at: x) { ($0 * $0 + $0).sum().item() }, x * 2 + T.ones([4]))
  }

  @Test func unusedInputHasZeroGradient() {
    let g = gradient(at: random([2]), random([3])) { a, _ in a.sum().item() }
    #expect(g.1.values.allSatisfy { $0 == 0 })
  }

  @Test func tiesShareTheMaximumsGradient() {
    let x = T(shape: [3], values: [2, 2, 1])
    expectClose(gradient(at: x) { $0.max(axis: 0).item() }, T(shape: [3], values: [0.5, 0.5, 0]))
  }

  @Test func controlFlow() {
    let x = random([3])
    let g = gradient(at: x) { input -> Double in
      var y = input
      for _ in 0..<3 { y = y * 2 }
      return y.sum().item()
    }
    expectClose(g, T.full([3], 8))
  }
}
