// Elementwise building blocks and the activation functions made from them.

extension Tensor where Element: FloatingElement {
  @differentiable(reverse)
  public func abs() -> Tensor { map(.abs) }
  /// The Gauss error function.
  @differentiable(reverse)
  public func erf() -> Tensor { map(.erf) }
  /// log(1 + exp(x)), without overflow.
  @differentiable(reverse)
  public func softplus() -> Tensor { map(.softplus) }

  /// The larger of each pair, with broadcasting. Ties send the gradient to `self`.
  @differentiable(reverse)
  public func maximum(_ other: Tensor) -> Tensor { Tensor.zipped(self, other, .maximum) }
  /// The smaller of each pair, with broadcasting. Ties send the gradient to `self`.
  @differentiable(reverse)
  public func minimum(_ other: Tensor) -> Tensor { -((-self).maximum(-other)) }

  /// 1 where `self >= other`, else 0. Has no gradient.
  public func isAtLeast(_ other: Tensor) -> Tensor { Tensor.zipped(self, other, .greaterOrEqual) }

  /// Values limited to `low...high`. Leave a bound out to not limit that side.
  @differentiable(reverse, wrt: self)
  public func clamped(min low: Element? = nil, max high: Element? = nil) -> Tensor {
    var result = self
    if let low { result = result.maximum(withoutDerivative(at: Tensor(low))) }
    if let high { result = result.minimum(withoutDerivative(at: Tensor(high))) }
    return result
  }

  @derivative(of: abs)
  @usableFromInline
  func vjpAbs() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let shape = self.shape
    return (abs(), { v in v.expanded(to: shape) * self.map(.sign) })
  }

  @derivative(of: erf)
  @usableFromInline
  func vjpErf() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let shape = self.shape
    return (erf(), { v in
      // 2 / sqrt(pi) * exp(-x^2)
      v.expanded(to: shape) * (-(self * self)).exp() * Element(1.1283791670955126)
    })
  }

  @derivative(of: softplus)
  @usableFromInline
  func vjpSoftplus() -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let shape = self.shape
    return (softplus(), { v in v.expanded(to: shape) * self.sigmoid() })
  }

  @derivative(of: maximum)
  @usableFromInline
  func vjpMaximum(_ other: Tensor) -> (value: Tensor, pullback: (Tensor) -> (Tensor, Tensor)) {
    let value = maximum(other)
    let (a, b, out) = (shape, other.shape, value.shape)
    let tookSelf = isAtLeast(other)
    return (value, { v in
      let v = v.expanded(to: out)
      let left = v * tookSelf
      return (left.summed(to: a), (v - left).summed(to: b))
    })
  }
}

// MARK: - Activations

extension Tensor where Element: FloatingElement {
  @differentiable(reverse, wrt: self)
  public func leakyRelu(slope: Element = 0.01) -> Tensor {
    relu() - (-self).relu() * slope
  }

  @differentiable(reverse, wrt: self)
  public func elu(alpha: Element = 1) -> Tensor {
    relu() + ((-(-self).relu()).exp() - Tensor(1)) * alpha
  }

  @differentiable(reverse)
  public func selu() -> Tensor { elu(alpha: 1.6732632423543772) * Element(1.0507009873554805) }

  @differentiable(reverse, wrt: self)
  public func celu(alpha: Element = 1) -> Tensor {
    relu() + ((-(-self).relu() / alpha).exp() - Tensor(1)) * alpha
  }

  /// `approximate` uses the tanh formula.
  @differentiable(reverse)
  public func gelu(approximate: Bool = false) -> Tensor {
    if approximate {
      let inner = (self + self * self * self * Element(0.044715)) * Element(0.7978845608028654)
      return self * (inner.tanh() + Tensor(1)) * Element(0.5)
    }
    return self * ((self * Element(0.7071067811865476)).erf() + Tensor(1)) * Element(0.5)
  }

  @differentiable(reverse)
  public func silu() -> Tensor { self * sigmoid() }

  @differentiable(reverse)
  public func mish() -> Tensor { self * softplus().tanh() }

  @differentiable(reverse, wrt: self)
  public func softplus(beta: Element, threshold: Element = 20) -> Tensor {
    // Above the threshold the function is treated as the identity, as in PyTorch.
    let linear = withoutDerivative(at: (self * beta).isAtLeast(Tensor(threshold)))
    let smooth = (self * beta).softplus() / beta
    return smooth * (Tensor(1) - linear) + self * linear
  }

  @differentiable(reverse)
  public func logSigmoid() -> Tensor { -(-self).softplus() }

  @differentiable(reverse)
  public func softsign() -> Tensor { self / (abs() + Tensor(1)) }

  @differentiable(reverse)
  public func tanhShrink() -> Tensor { self - tanh() }

  @differentiable(reverse, wrt: self)
  public func hardTanh(min low: Element = -1, max high: Element = 1) -> Tensor {
    clamped(min: low, max: high)
  }

  @differentiable(reverse)
  public func relu6() -> Tensor { clamped(min: 0, max: 6) }

  @differentiable(reverse)
  public func hardSigmoid() -> Tensor {
    (self / Element(6) + Tensor(0.5)).clamped(min: 0, max: 1)
  }

  @differentiable(reverse)
  public func hardSwish() -> Tensor { self * hardSigmoid() }

  /// Zero inside `[-lambda, lambda]`, unchanged outside.
  @differentiable(reverse, wrt: self)
  public func hardShrink(lambda: Element = 0.5) -> Tensor {
    let outside = withoutDerivative(
      at: Tensor(1) - Tensor(lambda).isAtLeast(map(.abs)))
    return self * outside
  }

  /// Moves values towards zero by `lambda`.
  @differentiable(reverse, wrt: self)
  public func softShrink(lambda: Element = 0.5) -> Tensor {
    (self - Tensor(lambda)).relu() - (-self - Tensor(lambda)).relu()
  }

  /// `value` where `self` is not above `threshold`.
  @differentiable(reverse, wrt: self)
  public func thresholded(_ threshold: Element, value: Element) -> Tensor {
    let replaced = withoutDerivative(at: Tensor(threshold).isAtLeast(self))
    return self * (Tensor(1) - replaced) + replaced * value
  }

  /// Splits `axis` into halves `a` and `b`, giving `a * sigmoid(b)`.
  @differentiable(reverse)
  public func glu(axis: Int = -1) -> Tensor {
    let axis = withoutDerivative(at: normalized(axis: axis))
    let size = withoutDerivative(at: shape[axis])
    precondition(size % 2 == 0, "glu needs an even size, got \(size)")
    return slice(0..<size / 2, axis: axis) * slice(size / 2..<size, axis: axis).sigmoid()
  }

  @differentiable(reverse)
  public func softmin(axis: Int = -1) -> Tensor { (-self).softmax(axis: axis) }
}

public enum Activation: Sendable, Equatable {
  case identity, relu, tanh, sigmoid
  case relu6, selu, silu, mish, logSigmoid, softsign, tanhShrink, hardSigmoid, hardSwish
  case leakyRelu(slope: Float = 0.01)
  case elu(alpha: Float = 1)
  case celu(alpha: Float = 1)
  case gelu(approximate: Bool = false)
  case softplus(beta: Float = 1, threshold: Float = 20)
  case hardTanh(min: Float = -1, max: Float = 1)
  case hardShrink(lambda: Float = 0.5)
  case softShrink(lambda: Float = 0.5)
  case threshold(Float, value: Float)
  /// These work along the last axis. `softmax` on `[batch, height, width, channels]` is
  /// therefore PyTorch's `Softmax2d`.
  case softmax, softmin, logSoftmax, glu

  @differentiable(reverse)
  public func callAsFunction(_ x: Tensor<Float>) -> Tensor<Float> {
    switch self {
    case .identity: return x
    case .relu: return x.relu()
    case .tanh: return x.tanh()
    case .sigmoid: return x.sigmoid()
    case .relu6: return x.relu6()
    case .selu: return x.selu()
    case .silu: return x.silu()
    case .mish: return x.mish()
    case .logSigmoid: return x.logSigmoid()
    case .softsign: return x.softsign()
    case .tanhShrink: return x.tanhShrink()
    case .hardSigmoid: return x.hardSigmoid()
    case .hardSwish: return x.hardSwish()
    case .leakyRelu(let slope): return x.leakyRelu(slope: slope)
    case .elu(let alpha): return x.elu(alpha: alpha)
    case .celu(let alpha): return x.celu(alpha: alpha)
    case .gelu(let approximate): return x.gelu(approximate: approximate)
    case .softplus(let beta, let threshold): return x.softplus(beta: beta, threshold: threshold)
    case .hardTanh(let low, let high): return x.hardTanh(min: low, max: high)
    case .hardShrink(let lambda): return x.hardShrink(lambda: lambda)
    case .softShrink(let lambda): return x.softShrink(lambda: lambda)
    case .threshold(let limit, let value): return x.thresholded(limit, value: value)
    case .softmax: return x.softmax()
    case .softmin: return x.softmin()
    case .logSoftmax: return x.logSoftmax()
    case .glu: return x.glu()
    }
  }
}

/// An activation as a layer, to put in `Sequential`.
@Model
public struct ActivationLayer: Layer {
  @noDerivative public let activation: Activation

  public init(_ activation: Activation) { self.activation = activation }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    activation(input)
  }
}

/// ReLU with a learned slope below zero: one for all channels, or one per channel (the last
/// axis).
@Model
public struct PReLU: Layer {
  public var slope: Tensor<Float>

  public init(channels: Int = 1, initialSlope: Float = 0.25) {
    slope = Tensor(shape: [channels], repeating: initialSlope)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    input.relu() - (-input).relu() * slope
  }
}

/// Leaky ReLU whose slope is drawn from `lower...upper` for each element while training,
/// and is the middle of that range otherwise.
@Model
public struct RReLU: Layer {
  @noDerivative public let lower: Float
  @noDerivative public let upper: Float
  @noDerivative public let random: RandomSource

  public init(lower: Float = 1.0 / 8, upper: Float = 1.0 / 3, seed: UInt64 = 0) {
    precondition(lower <= upper, "lower slope \(lower) is above upper \(upper)")
    self.lower = lower
    self.upper = upper
    random = RandomSource(seed: seed)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    if mode == .inference { return input.leakyRelu(slope: (lower + upper) / 2) }
    return input.relu() - (-input).relu() * withoutDerivative(at: slopes(input.shape))
  }

  private func slopes(_ shape: [Int]) -> Tensor<Float> {
    Tensor(shape: shape, values: random.uniform(shape).values.map { lower + $0 * (upper - lower) })
  }
}
