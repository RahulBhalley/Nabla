/// Stochastic gradient descent with optional momentum.
public struct SGD<Model: ParameterContainer> {
  public var learningRate: Float
  public var momentum: Float
  var velocity: Model.TangentVector

  public init(for model: Model, learningRate: Float, momentum: Float = 0) {
    self.learningRate = learningRate
    self.momentum = momentum
    // Zeros shaped like the parameters, so that the state can be saved at any time.
    velocity = model.parameterValues.scaled(by: 0)
  }

  public mutating func update(_ model: inout Model, with gradient: Model.TangentVector) {
    let momentum = self.momentum
    velocity.combine(gradient) { v, g in v = v * momentum + g }
    model.move(by: velocity.scaled(by: -learningRate))
  }
}

/// Adam. With `weightDecay` above zero it is AdamW: decay is applied to every
/// parameter, biases included, separately from the gradient.
public struct Adam<Model: ParameterContainer> {
  public var learningRate: Float
  public var beta1: Float
  public var beta2: Float
  public var epsilon: Float
  public var weightDecay: Float
  var first: Model.TangentVector
  var second: Model.TangentVector
  var steps = 0

  public init(
    for model: Model, learningRate: Float = 0.001, beta1: Float = 0.9, beta2: Float = 0.999,
    epsilon: Float = 1e-8, weightDecay: Float = 0
  ) {
    self.learningRate = learningRate
    self.beta1 = beta1
    self.beta2 = beta2
    self.epsilon = epsilon
    self.weightDecay = weightDecay
    first = model.parameterValues.scaled(by: 0)
    second = first
  }

  public mutating func update(_ model: inout Model, with gradient: Model.TangentVector) {
    steps += 1
    let (beta1, beta2, epsilon) = (self.beta1, self.beta2, self.epsilon)
    first.combine(gradient) { m, g in m = m * beta1 + g * (1 - beta1) }
    second.combine(gradient) { v, g in v = v * beta2 + g * g * (1 - beta2) }

    // Correct the bias towards zero in the early steps.
    let correction1 = 1 - Float.power(beta1, Float(steps))
    let correction2 = 1 - Float.power(beta2, Float(steps))
    var step = first.scaled(by: 1 / correction1)
    step.combine(second) { s, v in
      s = s / ((v / correction2).sqrt() + Tensor.full(v.shape, epsilon))
    }
    if weightDecay != 0 {
      let decay = weightDecay
      step.combine(model.parameterValues) { s, value in s = s + value * decay }
    }
    model.move(by: step.scaled(by: -learningRate))
  }
}

/// Adadelta, as `torch.optim.Adadelta`.
public struct Adadelta<Model: ParameterContainer> {
  public var learningRate: Float
  public var rho: Float
  public var epsilon: Float
  public var weightDecay: Float
  var squares: Model.TangentVector
  var changes: Model.TangentVector

  public init(
    for model: Model, learningRate: Float = 1, rho: Float = 0.9, epsilon: Float = 1e-6,
    weightDecay: Float = 0
  ) {
    self.learningRate = learningRate
    self.rho = rho
    self.epsilon = epsilon
    self.weightDecay = weightDecay
    squares = model.parameterValues.scaled(by: 0)
    changes = squares
  }

  public mutating func update(_ model: inout Model, with gradient: Model.TangentVector) {
    let (rho, epsilon) = (self.rho, self.epsilon)
    var step = gradient
    if weightDecay != 0 {
      let decay = weightDecay
      step.combine(model.parameterValues) { s, value in s = s + value * decay }
    }
    squares.combine(step) { v, g in v = v * rho + g * g * (1 - rho) }
    // A gradient scaled by the ratio of recent step sizes to recent gradient sizes.
    step.combine(changes) { s, u in s = s * (u + Tensor.full(u.shape, epsilon)).sqrt() }
    step.combine(squares) { s, v in s = s / (v + Tensor.full(v.shape, epsilon)).sqrt() }
    changes.combine(step) { u, d in u = u * rho + d * d * (1 - rho) }
    model.move(by: step.scaled(by: -learningRate))
  }
}
