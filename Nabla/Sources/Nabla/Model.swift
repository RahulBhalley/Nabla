@_exported import _Differentiation

/// Makes a struct of layers or weights differentiable and updatable by optimizers.
@attached(member, names: named(TangentVector), named(move))
@attached(extension, conformances: Differentiable)
public macro Model() = #externalMacro(module: "NablaMacros", type: "ModelMacro")

/// A gradient-like structure whose tensors can be visited pairwise.
public protocol ParameterVector: AdditiveArithmetic, Differentiable {
  mutating func combine(_ other: Self, _ body: (inout Tensor<Float>, Tensor<Float>) -> Void)
}

extension Tensor: ParameterVector where Element == Float {
  public mutating func combine(_ other: Tensor, _ body: (inout Tensor, Tensor) -> Void) {
    body(&self, other)
  }
}
