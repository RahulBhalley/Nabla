// torch.nn.utils.
import Foundation

// MARK: - Gradient clipping

extension ParameterVector {
  /// The `p`-norm of all the values together; `p` may be infinity. PyTorch's `get_total_norm`.
  public func totalNorm(p: Float = 2) -> Float {
    precondition(p > 0, "p must be positive")
    if p == 2 {
      // Summed where the gradients are, so that only one number is copied to main memory.
      var squares = Tensor<Float>(0)
      for value in tensors(of: self) { squares = squares + (value * value).sum() }
      return squares.item().squareRoot()
    }
    let all = tensors(of: self).flatMap(\.values)
    if p == .infinity { return all.reduce(0) { Swift.max($0, Swift.abs($1)) } }
    let sum = all.reduce(0.0) { $0 + Foundation.pow(Double(Swift.abs($1)), Double(p)) }
    return Float(Foundation.pow(sum, 1 / Double(p)))
  }

  /// Scales everything down so that the total norm is at most `limit`, and returns the norm
  /// it had before. PyTorch's `clip_grad_norm_` and `clip_grads_with_norm_`.
  @discardableResult
  public mutating func clipNorm(to limit: Float, p: Float = 2) -> Float {
    let norm = totalNorm(p: p)
    let factor = limit / (norm + 1e-6)
    if factor < 1 {
      let copy = self
      combine(copy) { value, _ in value = value * Tensor(factor) }
    }
    return norm
  }

  /// Limits every value to `-limit...limit`. PyTorch's `clip_grad_value_`.
  public mutating func clipValues(to limit: Float) {
    let copy = self
    combine(copy) { value, _ in value = value.clamped(min: -limit, max: limit) }
  }
}

// MARK: - Parameters as one vector

extension ParameterContainer {
  /// Every parameter in declaration order, as one vector.
  public func flattenedParameters() -> Tensor<Float> {
    let values = tensors(of: parameterValues).flatMap(\.values)
    return Tensor(shape: [values.count], values: values)
  }

  /// The reverse of `flattenedParameters`.
  public mutating func setFlattenedParameters(_ vector: Tensor<Float>) {
    let current = tensors(of: parameterValues)
    let total = current.reduce(0) { $0 + $1.count }
    precondition(vector.shape == [total], "need a vector of \(total) values, got \(vector.shape)")
    let values = vector.values
    var start = 0
    let replaced = current.map { tensor -> Tensor<Float> in
      defer { start += tensor.count }
      return Tensor(shape: tensor.shape, values: Array(values[start..<start + tensor.count]))
    }
    parameterValues = replacing(parameterValues, with: replaced)
  }
}

// MARK: - Reparameterizations

extension Tensor where Element == Float {
  /// `magnitude * self / norm`, with one norm and magnitude per output (the last axis):
  /// weight normalization.
  @differentiable(reverse)
  public func weightNormalized(magnitude: Tensor<Float>) -> Tensor<Float> {
    let axes = withoutDerivative(at: Array(0..<rank - 1))
    return self / (self * self).sum(axes: axes, keepDimensions: true).sqrt() * magnitude
  }

  /// Divided by its largest singular value, estimated by power iteration: spectral
  /// normalization. Axes before the last are treated as one.
  @differentiable(reverse)
  public func spectralNormalized(iterations: Int = 30) -> Tensor<Float> {
    let sizes = withoutDerivative(at: [count / shape[rank - 1], shape[rank - 1]])
    let matrix = reshaped(to: sizes)
    let (left, right) = withoutDerivative(at: matrix.topSingularVectors(iterations: iterations))
    let sigma = matmul(matmul(left, matrix), right)
    let shape = withoutDerivative(at: self.shape)
    return (matrix / sigma).reshaped(to: shape)
  }

  /// `[1, rows]` and `[columns, 1]` unit vectors for the largest singular value.
  private func topSingularVectors(iterations: Int) -> (Tensor<Float>, Tensor<Float>) {
    let (rows, columns) = (shape[0], shape[1])
    var generator = SeededGenerator(seed: 0)
    var right = Tensor<Float>.randomNormal([columns, 1], using: &generator)
    func unit(_ x: Tensor<Float>) -> Tensor<Float> {
      let norm = (x * x).sum().item().squareRoot()
      return x / Tensor(Swift.max(norm, 1e-12))
    }
    var left = Tensor<Float>.zeros([rows, 1])
    for _ in 0..<Swift.max(iterations, 1) {
      left = unit(matmul(self, right))
      right = unit(matmul(transposed(), left))
    }
    return (left.transposed(), right)
  }

  /// A matrix with orthonormal columns made from this one by Gram-Schmidt: an orthogonal
  /// parametrization. Needs at least as many rows as columns, with independent columns.
  @differentiable(reverse)
  public func orthogonalized() -> Tensor<Float> {
    let (rows, columns) = withoutDerivative(at: (shape[0], shape[1]))
    var result = unitColumn(0)
    for column in 1..<withoutDerivative(at: columns) {
      result = result.appendingOrthogonal(slice(column..<column + 1, axis: 1))
    }
    return result.reshaped(to: [rows, columns])
  }

  @differentiable(reverse)
  private func unitColumn(_ column: Int) -> Tensor<Float> {
    let part = slice(column..<column + 1, axis: 1)
    return part / (part * part).sum().sqrt()
  }

  @differentiable(reverse, wrt: (self, column))
  private func appendingOrthogonal(_ column: Tensor<Float>) -> Tensor<Float> {
    let rest = column - matmul(self, matmul(transposed(), column))
    return concatenated(with: rest / (rest * rest).sum().sqrt(), axis: 1)
  }
}

// MARK: - Pruning

/// Masks of 0s and 1s; multiply a weight by one to prune it, and again after each update.
public enum Pruning {
  private static func mask(_ shape: [Int], removing order: [Int], _ amount: Float) -> Tensor<Float> {
    precondition(amount >= 0 && amount <= 1, "the amount is a fraction")
    var values = [Float](repeating: 1, count: order.count)
    // Halves round to the even number, as in PyTorch.
    let count = Int((Float(order.count) * amount).rounded(.toNearestOrEven))
    for index in order.prefix(count) { values[index] = 0 }
    return Tensor(shape: shape, values: values)
  }

  /// Removes the fraction `amount` with the smallest magnitude.
  public static func smallest(_ weight: Tensor<Float>, amount: Float) -> Tensor<Float> {
    global([weight], amount: amount)[0]
  }

  /// Removes the smallest magnitudes across several weights together.
  public static func global(_ weights: [Tensor<Float>], amount: Float) -> [Tensor<Float>] {
    let all = weights.flatMap(\.values)
    let order = all.indices.sorted { Swift.abs(all[$0]) < Swift.abs(all[$1]) }
    let combined = mask([all.count], removing: order, amount).values
    var start = 0
    return weights.map { weight in
      defer { start += weight.count }
      return Tensor(shape: weight.shape, values: Array(combined[start..<start + weight.count]))
    }
  }

  /// Removes a random fraction.
  public static func random(
    _ shape: [Int], amount: Float, using generator: inout SeededGenerator
  ) -> Tensor<Float> {
    let order = Array(0..<elementCount(shape)).shuffled(using: &generator)
    return mask(shape, removing: order, amount)
  }

  /// Removes whole slices along `axis` (for example output channels) with the smallest
  /// `n`-norm.
  public static func structured(
    _ weight: Tensor<Float>, amount: Float, n: Float = 2, axis: Int = -1
  ) -> Tensor<Float> {
    let axis = axis < 0 ? weight.rank + axis : axis
    precondition(axis >= 0 && axis < weight.rank, "no such axis")
    let size = weight.shape[axis]
    let inner = elementCount(Array(weight.shape[(axis + 1)...]))
    let slices = weight.values.indices.map { $0 / inner % size }
    var norms = [Float](repeating: 0, count: size)
    for (value, index) in zip(weight.values, slices) {
      if n == .infinity {
        norms[index] = Swift.max(norms[index], Swift.abs(value))
      } else {
        norms[index] += Foundation.pow(Swift.abs(value), n)
      }
    }
    let order = norms.indices.sorted { norms[$0] < norms[$1] }
    let kept = mask([size], removing: order, amount).values
    return Tensor(shape: weight.shape, values: slices.map { kept[$0] })
  }
}

// MARK: - Fusing

private func folding(
  _ weight: Tensor<Float>, _ bias: Tensor<Float>, _ norm: BatchNorm
) -> (Tensor<Float>, Tensor<Float>) {
  let factor = norm.scale / (norm.statistics.variance + Tensor(norm.epsilon)).sqrt()
  return (weight * factor, (bias - norm.statistics.mean) * factor + norm.offset)
}

extension Dense {
  /// One layer that does what this layer followed by `norm` does at inference.
  public func fused(with norm: BatchNorm) -> Dense {
    precondition(activation == .identity, "only a layer without an activation can be fused")
    var result = self
    (result.weight, result.bias) = folding(weight, bias, norm)
    return result
  }
}

extension Conv2D {
  /// One layer that does what this layer followed by `norm` does at inference.
  public func fused(with norm: BatchNorm) -> Conv2D {
    precondition(activation == .identity, "only a layer without an activation can be fused")
    var result = self
    (result.weight, result.bias) = folding(weight, bias, norm)
    return result
  }
}

// MARK: - Sequences

/// Sequences of `[length, features]` of different lengths as one
/// `[batch, longest, features]` tensor, filled with `value`.
public func padSequences(_ sequences: [Tensor<Float>], value: Float = 0) -> Tensor<Float> {
  precondition(!sequences.isEmpty, "no sequences")
  precondition(
    sequences.allSatisfy { $0.rank == 2 && $0.shape[1] == sequences[0].shape[1] },
    "every sequence must be [length, features] with the same features")
  let longest = sequences.map { $0.shape[0] }.max()!
  let features = sequences[0].shape[1]
  var values: [Float] = []
  for sequence in sequences {
    values += sequence.values
    values += [Float](repeating: value, count: (longest - sequence.shape[0]) * features)
  }
  return Tensor(shape: [sequences.count, longest, features], values: values)
}

/// The reverse of `padSequences`.
public func unpadSequences(_ batch: Tensor<Float>, lengths: [Int]) -> [Tensor<Float>] {
  precondition(batch.rank == 3 && lengths.count == batch.shape[0], "need one length per sequence")
  return lengths.indices.map { row in
    batch.slice(row..<row + 1, axis: 0).slice(0..<lengths[row], axis: 1)
      .reshaped(to: [lengths[row], batch.shape[2]])
  }
}
