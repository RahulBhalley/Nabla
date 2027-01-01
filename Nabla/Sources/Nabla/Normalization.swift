import os

// torch.nn's normalization layers for `[batch, spatial..., channels]`.

extension Tensor where Element: FloatingElement {
  /// `(self - mean) / sqrt(variance + epsilon)`, measured over `axes`.
  @differentiable(reverse, wrt: self)
  public func standardized(axes: [Int], epsilon: Element) -> Tensor {
    let centered = self - mean(axes: axes, keepDimensions: true)
    let variance = (centered * centered).mean(axes: axes, keepDimensions: true)
    return centered / (variance + withoutDerivative(at: Tensor(epsilon))).sqrt()
  }

  /// Each value divided by a power of the mean square of its neighbouring channels.
  @differentiable(reverse, wrt: self)
  public func localResponseNormalized(
    size: Int, alpha: Element = 1e-4, beta: Element = 0.75, k: Element = 1
  ) -> Tensor {
    let squares = self * self
    var total = squares
    for step in 1..<withoutDerivative(at: size) {
      total = total.adding(neighbour: step, of: squares)
    }
    let share = withoutDerivative(at: Tensor(alpha / Element(size)))
    let floor = withoutDerivative(at: Tensor(k))
    return self / (total * share + floor).pow(beta)
  }

  /// Adds the neighbour at offset -1, 1, -2, 2, ... for `step` 1, 2, 3, 4, ..., which makes
  /// PyTorch's window of `size` centred on the channel. Outside the range counts as zero.
  @differentiable(reverse, wrt: (self, squares))
  private func adding(neighbour step: Int, of squares: Tensor) -> Tensor {
    let positions = withoutDerivative(at: shiftedPositions(step))
    return self + squares.selected(positions, axis: withoutDerivative(at: rank - 1))
  }

  private func shiftedPositions(_ step: Int) -> [Int] {
    let offset = step % 2 == 1 ? -(step + 1) / 2 : step / 2
    let channels = shape[rank - 1]
    return (0..<channels).map { $0 + offset >= 0 && $0 + offset < channels ? $0 + offset : -1 }
  }
}

/// The mean and variance a batch normalization collects while training. Copies of a model
/// share them. `saveWeights` stores them with the weights.
public final class RunningStatistics: Sendable {
  private let state: OSAllocatedUnfairLock<(mean: Tensor<Float>, variance: Tensor<Float>)>

  init(channels: Int) {
    state = OSAllocatedUnfairLock(initialState: (.zeros([channels]), .ones([channels])))
  }

  public var mean: Tensor<Float> {
    get { state.withLock { $0.mean } }
    set { state.withLock { $0.mean = newValue } }
  }

  public var variance: Tensor<Float> {
    get { state.withLock { $0.variance } }
    set { state.withLock { $0.variance = newValue } }
  }

  /// Moves towards a batch's values. `count` is the number of values per channel.
  func record(mean: Tensor<Float>, variance: Tensor<Float>, count: Int, momentum: Float) {
    let correction = Float(count) / Float(Swift.max(count - 1, 1))
    let keep = Tensor<Float>(1 - momentum)
    state.withLock {
      $0.mean = $0.mean * keep + mean * Tensor(momentum)
      $0.variance = $0.variance * keep + variance * Tensor(momentum * correction)
    }
  }
}

/// Batch normalization: PyTorch's `BatchNorm1d`, `2d` and `3d`. Training uses the batch's
/// statistics and records them; inference uses the recorded ones.
@Model
public struct BatchNorm: Layer {
  public var scale: Tensor<Float>
  public var offset: Tensor<Float>
  @noDerivative public let statistics: RunningStatistics
  @noDerivative public let momentum: Float
  @noDerivative public let epsilon: Float

  public init(channels: Int, momentum: Float = 0.1, epsilon: Float = 1e-5) {
    scale = .ones([channels])
    offset = .zeros([channels])
    statistics = RunningStatistics(channels: channels)
    self.momentum = momentum
    self.epsilon = epsilon
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let axes = withoutDerivative(at: Array(0..<input.rank - 1))
    let floor = withoutDerivative(at: Tensor<Float>(epsilon))
    if mode == .inference {
      let mean = withoutDerivative(at: statistics.mean)
      let variance = withoutDerivative(at: statistics.variance)
      return (input - mean) / (variance + floor).sqrt() * scale + offset
    }
    let mean = input.mean(axes: axes, keepDimensions: true)
    let centered = input - mean
    let variance = (centered * centered).mean(axes: axes, keepDimensions: true)
    remember(withoutDerivative(at: mean), withoutDerivative(at: variance), count: input.count)
    return centered / (variance + floor).sqrt() * scale + offset
  }

  private func remember(_ mean: Tensor<Float>, _ variance: Tensor<Float>, count: Int) {
    let channels = scale.count
    statistics.record(
      mean: mean.reshaped(to: [channels]), variance: variance.reshaped(to: [channels]),
      count: count / channels, momentum: momentum)
  }
}

/// Normalizes each example over groups of channels. One group per channel is PyTorch's
/// `InstanceNorm`.
@Model
public struct GroupNorm: Layer {
  public var scale: Tensor<Float>
  public var offset: Tensor<Float>
  @noDerivative public let groups: Int
  @noDerivative public let epsilon: Float

  public init(groups: Int, channels: Int, epsilon: Float = 1e-5) {
    precondition(groups > 0 && channels % groups == 0, "channels do not split into groups")
    scale = .ones([channels])
    offset = .zeros([channels])
    self.groups = groups
    self.epsilon = epsilon
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let shape = withoutDerivative(at: input.shape)
    let grouped = withoutDerivative(
      at: [shape[0], input.count / (shape[0] * shape[shape.count - 1]), groups,
        shape[shape.count - 1] / groups])
    let normal = input.reshaped(to: grouped).standardized(axes: [1, 3], epsilon: epsilon)
    return normal.reshaped(to: shape) * scale + offset
  }
}

/// Normalizes each channel of each example over its spatial axes, without learned values:
/// PyTorch's `InstanceNorm1d`, `2d` and `3d` with their default settings.
@Model
public struct InstanceNorm: Layer {
  @noDerivative public let epsilon: Float

  public init(epsilon: Float = 1e-5) { self.epsilon = epsilon }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let axes = withoutDerivative(at: Array(1..<input.rank - 1))
    return input.standardized(axes: axes, epsilon: epsilon)
  }
}

/// Divides by the root mean square of the last axis and rescales. No mean is subtracted.
@Model
public struct RMSNorm: Layer {
  public var scale: Tensor<Float>
  @noDerivative public let epsilon: Float

  public init(dimensions: Int, epsilon: Float = 1e-5) {
    scale = .ones([dimensions])
    self.epsilon = epsilon
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let square = (input * input).mean(axes: [-1], keepDimensions: true)
    return input / (square + withoutDerivative(at: Tensor(epsilon))).sqrt() * scale
  }
}

/// `x.localResponseNormalized` as a layer.
@Model
public struct LocalResponseNorm: Layer {
  @noDerivative public let size: Int
  @noDerivative public let alpha: Float
  @noDerivative public let beta: Float
  @noDerivative public let k: Float

  public init(size: Int, alpha: Float = 1e-4, beta: Float = 0.75, k: Float = 1) {
    precondition(size > 0, "size must be positive")
    (self.size, self.alpha, self.beta, self.k) = (size, alpha, beta, k)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    input.localResponseNormalized(size: size, alpha: alpha, beta: beta, k: k)
  }
}
