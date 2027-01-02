import _Differentiation

@_exported import _Differentiation

/// Makes a struct of layers or weights differentiable and updatable by optimizers.
@attached(member, names: named(TangentVector), named(move), named(parameterValues))
@attached(extension, conformances: Differentiable, ParameterContainer)
public macro Model() = #externalMacro(module: "NablaMacros", type: "ModelMacro")

/// A gradient-like structure whose tensors can be visited pairwise.
public protocol ParameterVector: AdditiveArithmetic, Differentiable {
  mutating func combine(_ other: Self, _ body: (inout Tensor<Float>, Tensor<Float>) -> Void)
}

extension ParameterVector {
  /// Every tensor multiplied by `factor`.
  public func scaled(by factor: Float) -> Self {
    var result = self
    result.combine(self) { value, _ in value = value * factor }
    return result
  }
}

/// Something that holds trainable parameters.
public protocol ParameterContainer: Differentiable where TangentVector: ParameterVector {
  /// The current parameters, laid out like a gradient. Used for weight decay and saving.
  var parameterValues: TangentVector { get set }
}

extension Tensor: ParameterVector where Element == Float {
  public mutating func combine(_ other: Tensor, _ body: (inout Tensor, Tensor) -> Void) {
    body(&self, other)
  }
}

extension Tensor: ParameterContainer where Element == Float {
  public var parameterValues: Tensor {
    get { self }
    set {
      precondition(newValue.shape == shape, "cannot replace shape \(shape) with \(newValue.shape)")
      self = newValue
    }
  }
}

// The tangent of an array of layers. Its `zero` is the empty array.
extension Array.DifferentiableView: ParameterVector where Element: ParameterVector {
  public mutating func combine(
    _ other: Self, _ body: (inout Tensor<Float>, Tensor<Float>) -> Void
  ) {
    if base.isEmpty { base = Array(repeating: .zero, count: other.base.count) }
    precondition(
      other.base.isEmpty || other.base.count == base.count,
      "gradients for \(base.count) and \(other.base.count) layers do not match")
    for index in base.indices {
      base[index].combine(other.base.isEmpty ? .zero : other.base[index], body)
    }
  }
}

extension Array: ParameterContainer where Element: ParameterContainer {
  public var parameterValues: TangentVector {
    get { TangentVector(map(\.parameterValues)) }
    set {
      precondition(newValue.base.count == count, "layer counts differ")
      for index in indices { self[index].parameterValues = newValue.base[index] }
    }
  }
}

/// The loss and its gradient, without waiting for the GPU to compute them.
///
/// `valueWithGradient` needs the loss as a number, so its closure calls `item()`, which makes
/// the CPU wait in the middle of every step while the GPU runs out of work. Here the loss stays
/// a tensor: read it later, or only now and then, and training keeps the GPU busy.
public func lossAndGradient<Model: Differentiable>(
  at model: Model, of loss: @differentiable(reverse) (Model) -> Tensor<Float>
) -> (loss: Tensor<Float>, gradient: Model.TangentVector) {
  let (value, pullback) = valueWithPullback(at: model, of: loss)
  return (value, pullback(Tensor(1)))
}
