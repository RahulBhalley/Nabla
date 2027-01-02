import _Differentiation

/// L-BFGS without a line search, as `torch.optim.LBFGS` by default. One `step` runs up to
/// `maxIterations` updates, asking the closure for the loss and gradient each time, so it
/// suits training on the whole data set at once.
public struct LBFGS<Model: ParameterContainer> {
  public var learningRate: Float
  public var maxIterations: Int
  public var historySize: Int
  public var toleranceGradient: Float
  public var toleranceChange: Float

  private var steps: [[Float]] = []  // s: changes of the parameters
  private var changes: [[Float]] = []  // y: changes of the gradient
  private var direction: [Float] = []
  private var rate: Float = 0
  private var scale: Float = 1
  private var previousGradient: [Float] = []
  private var iterations = 0

  public init(
    for model: Model, learningRate: Float = 1, maxIterations: Int = 20, historySize: Int = 100,
    toleranceGradient: Float = 1e-7, toleranceChange: Float = 1e-9
  ) {
    self.learningRate = learningRate
    self.maxIterations = maxIterations
    self.historySize = historySize
    self.toleranceGradient = toleranceGradient
    self.toleranceChange = toleranceChange
  }

  /// Returns the loss before the first update.
  @discardableResult
  public mutating func step(
    _ model: inout Model, _ closure: (Model) -> (value: Float, gradient: Model.TangentVector)
  ) -> Float {
    let shapes = tensors(of: model.parameterValues).map(\.shape)
    func evaluate(_ model: Model) -> (Float, [Float], Model.TangentVector) {
      let (value, gradient) = closure(model)
      // A parameter the loss does not use has the rank 0 zero as its gradient.
      let flat = zip(tensors(of: gradient), shapes).flatMap { $0.expanded(to: $1).values }
      return (value, flat, gradient)
    }

    var (loss, gradient, vector) = evaluate(model)
    let first = loss
    var evaluations = 1
    let maxEvaluations = maxIterations * 5 / 4
    if largest(gradient) <= toleranceGradient { return first }

    for iteration in 1...max(maxIterations, 1) {
      iterations += 1
      if iterations == 1 {
        direction = gradient.map { -$0 }
        scale = 1
      } else {
        let y = zip(gradient, previousGradient).map(-)
        let s = direction.map { $0 * rate }
        let curvature = dot(y, s)
        if curvature > 1e-10 {
          if changes.count == historySize {
            changes.removeFirst()
            steps.removeFirst()
          }
          changes.append(y)
          steps.append(s)
          scale = curvature / dot(y, y)
        }
        direction = twoLoop(gradient)
      }
      previousGradient = gradient
      let previousLoss = loss
      rate =
        iterations == 1
        ? min(1, 1 / gradient.reduce(0) { $0 + abs($1) }) * learningRate : learningRate
      if dot(gradient, direction) > -toleranceChange { break }

      // The gradient only lends its structure to the update.
      var next = 0
      let (d, t) = (direction, rate)
      model.move(
        by: replacing(
          vector.scaled(by: 0),
          with: shapes.map { shape in
            let count = shape.reduce(1, *)
            defer { next += count }
            return Tensor(shape: shape, values: d[next..<next + count].map { $0 * t })
          }))

      if iteration == maxIterations { break }
      (loss, gradient, vector) = evaluate(model)
      evaluations += 1
      if evaluations >= maxEvaluations || largest(gradient) <= toleranceGradient
        || largest(direction) * rate <= toleranceChange
        || abs(loss - previousLoss) < toleranceChange
      {
        break
      }
    }
    return first
  }

  /// The inverse Hessian approximation applied to the negated gradient.
  private func twoLoop(_ gradient: [Float]) -> [Float] {
    var q = gradient.map { -$0 }
    let inverse = changes.indices.map { 1 / dot(changes[$0], steps[$0]) }
    var alphas = [Float](repeating: 0, count: changes.count)
    for i in changes.indices.reversed() {
      alphas[i] = dot(steps[i], q) * inverse[i]
      add(&q, changes[i], times: -alphas[i])
    }
    var r = q.map { $0 * scale }
    for i in changes.indices {
      add(&r, steps[i], times: alphas[i] - dot(changes[i], r) * inverse[i])
    }
    return r
  }

  private func dot(_ a: [Float], _ b: [Float]) -> Float {
    var sum = 0.0
    for i in a.indices { sum += Double(a[i] * b[i]) }
    return Float(sum)
  }

  private func add(_ a: inout [Float], _ b: [Float], times factor: Float) {
    for i in a.indices { a[i] += b[i] * factor }
  }

  private func largest(_ a: [Float]) -> Float { a.reduce(0) { max($0, abs($1)) } }
}
