import Nabla
import Testing

typealias T = Tensor<Double>

func random(_ shape: [Int], seed: UInt64 = 1, low: Double = -1, high: Double = 1) -> T {
  var generator = SeededGenerator(seed: seed)
  return T.randomUniform(shape, low: low, high: high, using: &generator)
}

func expectClose(_ a: T, _ b: T, tolerance: Double = 1e-6, _ label: String = "",
  sourceLocation: SourceLocation = #_sourceLocation
) {
  #expect(a.shape == b.shape, "\(label) shapes \(a.shape) and \(b.shape)", sourceLocation: sourceLocation)
  for (x, y) in zip(a.values, b.values) where !(abs(x - y) <= tolerance * max(1, abs(y))) {
    Issue.record("\(label) \(a.values) is not \(b.values)", sourceLocation: sourceLocation)
    return
  }
}

private func numericalGradient(_ x: T, _ loss: (T) -> Double) -> T {
  let step = 1e-6
  let values = x.values.indices.map { i -> Double in
    var plus = x.values
    var minus = x.values
    plus[i] += step
    minus[i] -= step
    return (loss(T(shape: x.shape, values: plus)) - loss(T(shape: x.shape, values: minus))) / (2 * step)
  }
  return T(shape: x.shape, values: values)
}

/// Compares the derivative rule of `f` with finite differences, and feeds it the rank 0 zero tangent.
func checkGradient(
  _ x: T, sourceLocation: SourceLocation = #_sourceLocation,
  of f: @escaping @differentiable(reverse) (T) -> T
) {
  let output = f(x)
  let weights = random(output.shape, seed: 99)
  let analytic = gradient(at: x) { (f($0) * weights).sum().item() }
  let numeric = numericalGradient(x) { (f($0) * weights).sum().item() }
  expectClose(analytic, numeric, tolerance: 1e-5, sourceLocation: sourceLocation)

  let back = pullback(at: x, of: f)(.zero)
  #expect(back.values.allSatisfy { $0 == 0 }, sourceLocation: sourceLocation)
}

/// Checks both arguments of a two-input operation.
func checkGradient(
  _ a: T, _ b: T, sourceLocation: SourceLocation = #_sourceLocation,
  of f: @escaping @differentiable(reverse) (T, T) -> T
) {
  let weights = random(f(a, b).shape, seed: 99)
  let (da, db) = gradient(at: a, b) { (f($0, $1) * weights).sum().item() }
  expectClose(
    da, numericalGradient(a) { (f($0, b) * weights).sum().item() }, tolerance: 1e-5, "first",
    sourceLocation: sourceLocation)
  expectClose(
    db, numericalGradient(b) { (f(a, $0) * weights).sum().item() }, tolerance: 1e-5, "second",
    sourceLocation: sourceLocation)
  _ = pullback(at: a, b, of: f)(.zero)
}
