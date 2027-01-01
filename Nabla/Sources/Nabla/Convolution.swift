/// The geometry of sliding a window over `[batch, height, width, channels]`.
struct Window: Equatable {
  let input: [Int]
  let height: Int
  let width: Int
  let stride: Int
  let padding: Int

  init(input: [Int], height: Int, width: Int, stride: Int, padding: Int) {
    precondition(input.count == 4, "need [batch, height, width, channels], got \(input)")
    precondition(height > 0 && width > 0 && stride > 0 && padding >= 0, "bad window settings")
    precondition(
      input[1] + 2 * padding >= height && input[2] + 2 * padding >= width,
      "a \(height)x\(width) window does not fit \(input) with padding \(padding)")
    self.input = input
    self.height = height
    self.width = width
    self.stride = stride
    self.padding = padding
  }

  /// `[batch, rows, columns, height, width, channels]`.
  var output: [Int] {
    [
      input[0], (input[1] + 2 * padding - height) / stride + 1,
      (input[2] + 2 * padding - width) / stride + 1, height, width, input[3],
    ]
  }

  /// For each output element, the input element it copies, or -1 for padding.
  func offsets() -> [Int] {
    let out = output
    var offsets = [Int]()
    offsets.reserveCapacity(elementCount(out))
    for b in 0..<out[0] {
      for row in 0..<out[1] {
        for column in 0..<out[2] {
          for y in 0..<height {
            for x in 0..<width {
              let (i, j) = (row * stride + y - padding, column * stride + x - padding)
              let inside = i >= 0 && i < input[1] && j >= 0 && j < input[2]
              let start = ((b * input[1] + i) * input[2] + j) * input[3]
              for c in 0..<input[3] { offsets.append(inside ? start + c : -1) }
            }
          }
        }
      }
    }
    return offsets
  }
}

extension Tensor where Element: FloatingElement {
  /// Every `height` x `width` window of `[batch, h, w, channels]`, padded with zeros.
  @differentiable(reverse)
  public func patches(height: Int, width: Int, stride: Int = 1, padding: Int = 0) -> Tensor {
    extracted(Window(input: shape, height: height, width: width, stride: stride, padding: padding))
  }

  private func extracted(_ window: Window) -> Tensor {
    if let result = gpuPatches(window) { return result }
    let values = self.values
    return Tensor(
      shape: window.output, values: window.offsets().map { $0 < 0 ? .zeroValue : values[$0] })
  }

  /// The reverse of `patches`: adds every window element back where it came from.
  private func combined(_ window: Window) -> Tensor {
    if let result = gpuUnpatches(window) { return result }
    var result = [Element](repeating: .zeroValue, count: elementCount(window.input))
    for (value, offset) in zip(values, window.offsets()) where offset >= 0 {
      result[offset] += value
    }
    return Tensor(shape: window.input, values: result)
  }

  @derivative(of: patches)
  @usableFromInline
  func vjpPatches(height: Int, width: Int, stride: Int, padding: Int) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    let window = Window(
      input: shape, height: height, width: width, stride: stride, padding: padding)
    return (extracted(window), { v in v.expanded(to: window.output).combined(window) })
  }

  /// The largest value of each channel in each window.
  @differentiable(reverse)
  public func maxPool2d(size: Int, stride: Int? = nil) -> Tensor {
    let windows = patches(height: size, width: size, stride: stride ?? size)
    let out = withoutDerivative(at: windows.shape)
    return windows.reshaped(to: [out[0], out[1], out[2], size * size, out[5]]).max(axis: 3)
  }
}

/// A 2D convolution over `[batch, height, width, channels]`.
@Model
public struct Conv2D: Layer {
  /// `[kernel * kernel * inputs, outputs]`.
  public var weight: Tensor<Float>
  public var bias: Tensor<Float>
  @noDerivative public let size: Int
  @noDerivative public let stride: Int
  @noDerivative public let padding: Int
  @noDerivative public let activation: Activation

  public init(
    inputs: Int, outputs: Int, size: Int, stride: Int = 1, padding: Int = 0,
    activation: Activation = .identity, using generator: inout SeededGenerator
  ) {
    let limit = (6 / Double(size * size * (inputs + outputs))).squareRoot()
    weight = .randomUniform(
      [size * size * inputs, outputs], low: -limit, high: limit, using: &generator)
    bias = .zeros([outputs])
    self.size = size
    self.stride = stride
    self.padding = padding
    self.activation = activation
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let windows = input.patches(height: size, width: size, stride: stride, padding: padding)
    let out = withoutDerivative(at: windows.shape)
    let flat = windows.reshaped(to: [out[0] * out[1] * out[2], out[3] * out[4] * out[5]])
    let channels = withoutDerivative(at: weight.shape[1])
    return activation(matmul(flat, weight) + bias)
      .reshaped(to: [out[0], out[1], out[2], channels])
  }
}
