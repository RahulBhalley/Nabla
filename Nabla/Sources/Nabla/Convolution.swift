/// The geometry of sliding a window over `[batch, depth, height, width, channels]`. One and
/// two dimensional windows use sizes of 1 for the axes they do not have.
struct Window: Equatable {
  let input: [Int]
  let size: [Int]
  let stride: [Int]
  let padding: [Int]
  let dilation: [Int]

  init(input: [Int], size: [Int], stride: [Int], padding: [Int], dilation: [Int]) {
    precondition(input.count == 5)
    precondition(
      size.allSatisfy { $0 > 0 } && stride.allSatisfy { $0 > 0 } && padding.allSatisfy { $0 >= 0 }
        && dilation.allSatisfy { $0 > 0 }, "bad window settings")
    for axis in 0..<3 {
      precondition(
        input[axis + 1] + 2 * padding[axis] >= dilation[axis] * (size[axis] - 1) + 1,
        "a window of \(size) does not fit \(input) with padding \(padding)")
    }
    self.input = input
    self.size = size
    self.stride = stride
    self.padding = padding
    self.dilation = dilation
  }

  /// How many places the window takes along each axis.
  var places: [Int] {
    (0..<3).map {
      (input[$0 + 1] + 2 * padding[$0] - dilation[$0] * (size[$0] - 1) - 1) / stride[$0] + 1
    }
  }

  /// `[batch, places..., size..., channels]`.
  var output: [Int] { [input[0]] + places + size + [input[4]] }

  /// For each output element, the input element it copies, or -1 for padding.
  func offsets() -> [Int] {
    let places = self.places
    var offsets = [Int]()
    offsets.reserveCapacity(elementCount(output))
    func position(_ axis: Int, _ place: Int, _ k: Int) -> Int {
      let i = place * stride[axis] + k * dilation[axis] - padding[axis]
      return i >= 0 && i < input[axis + 1] ? i : -1
    }
    for b in 0..<input[0] {
      for o0 in 0..<places[0] {
        for o1 in 0..<places[1] {
          for o2 in 0..<places[2] {
            for k0 in 0..<size[0] {
              let x = position(0, o0, k0)
              for k1 in 0..<size[1] {
                let y = position(1, o1, k1)
                for k2 in 0..<size[2] {
                  let z = position(2, o2, k2)
                  let inside = x >= 0 && y >= 0 && z >= 0
                  let start = (((b * input[1] + x) * input[2] + y) * input[3] + z) * input[4]
                  for c in 0..<input[4] { offsets.append(inside ? start + c : -1) }
                }
              }
            }
          }
        }
      }
    }
    return offsets
  }
}

/// `value` repeated for each spatial axis if only one is given, then padded with 1s or 0s to
/// three axes.
func spatial(_ value: [Int], _ count: Int, fill: Int) -> [Int] {
  precondition(
    value.count == 1 || value.count == count, "need 1 or \(count) values, got \(value)")
  let full = value.count == count ? value : Array(repeating: value[0], count: count)
  return Array(repeating: fill, count: 3 - count) + full
}

extension Tensor where Element: FloatingElement {
  func window(_ size: [Int], _ stride: [Int]?, _ padding: [Int], _ dilation: [Int]) -> Window {
    let count = rank - 2
    precondition(
      count >= 1 && count <= 3, "need [batch, 1 to 3 spatial axes, channels], got \(shape)")
    let sizes = spatial(size, count, fill: 1)
    return Window(
      input: [shape[0]] + Array(repeating: 1, count: 3 - count) + shape.dropFirst(),
      size: sizes, stride: stride.map { spatial($0, count, fill: 1) } ?? sizes,
      padding: spatial(padding, count, fill: 0), dilation: spatial(dilation, count, fill: 1))
  }

  /// Every window of `[batch, spatial..., channels]`, padded with zeros: the result is
  /// `[batch, places..., size..., channels]`. Give one value for all spatial axes, or one each.
  @differentiable(reverse)
  public func windows(
    size: [Int], stride: [Int] = [1], padding: [Int] = [0], dilation: [Int] = [1]
  ) -> Tensor {
    let window = self.window(size, stride, padding, dilation)
    let count = rank - 2
    let out = window.output
    // Drop the axes that were added to make three.
    let shape = [out[0]] + out[(4 - count)..<4] + out[(7 - count)..<7] + [out[7]]
    return extracted(window).reshaped(to: Array(shape))
  }

  /// `windows` for `[batch, height, width, channels]`.
  @differentiable(reverse)
  public func patches(height: Int, width: Int, stride: Int = 1, padding: Int = 0) -> Tensor {
    windows(size: [height, width], stride: [stride], padding: [padding])
  }

  private func extracted(_ window: Window) -> Tensor {
    if let result = gpuPatches(window) { return result }
    let values = self.values
    return Tensor(
      shape: window.output, values: window.offsets().map { $0 < 0 ? .zeroValue : values[$0] })
  }

  /// The reverse of `extracted`: adds every window element back where it came from.
  private func combined(_ window: Window) -> Tensor {
    if let result = gpuUnpatches(window) { return result }
    var result = [Element](repeating: .zeroValue, count: elementCount(window.input))
    for (value, offset) in zip(values, window.offsets()) where offset >= 0 {
      result[offset] += value
    }
    return Tensor(shape: window.input, values: result)
  }

  /// Adds windows back together: the reverse of `windows`, and PyTorch's `Fold`. The input
  /// is `[batch, places..., size..., channels]` and `output` gives the spatial sizes.
  @differentiable(reverse)
  public func combiningWindows(
    output: [Int], size: [Int], stride: [Int] = [1], padding: [Int] = [0], dilation: [Int] = [1]
  ) -> Tensor {
    let window = foldWindow(output, size, stride, padding, dilation)
    let shape = [window.input[0]] + output + [window.input[4]]
    return reshaped(to: window.output).combined(window).reshaped(to: shape)
  }

  private func foldWindow(
    _ output: [Int], _ size: [Int], _ stride: [Int], _ padding: [Int], _ dilation: [Int]
  ) -> Window {
    let count = output.count
    precondition(count >= 1 && count <= 3 && rank == 2 + 2 * count, "bad shape \(shape)")
    let window = Window(
      input: [shape[0]] + Array(repeating: 1, count: 3 - count) + output + [shape[rank - 1]],
      size: spatial(size, count, fill: 1), stride: spatial(stride, count, fill: 1),
      padding: spatial(padding, count, fill: 0), dilation: spatial(dilation, count, fill: 1))
    let places = Array(repeating: 1, count: 3 - count) + shape[1...count]
    precondition(
      window.places == places && Array(window.output[(7 - count)..<7]) == Array(shape[(count + 1)..<(rank - 1)]),
      "\(shape) is not the windows of an output of \(output)")
    return window
  }

  @derivative(of: windows)
  @usableFromInline
  func vjpWindows(size: [Int], stride: [Int], padding: [Int], dilation: [Int]) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    let window = self.window(size, stride, padding, dilation)
    let value = windows(size: size, stride: stride, padding: padding, dilation: dilation)
    let (source, out) = (shape, value.shape)
    return (value, { v in
      v.expanded(to: out).reshaped(to: window.output).combined(window).reshaped(to: source)
    })
  }

  @derivative(of: combiningWindows)
  @usableFromInline
  func vjpCombiningWindows(
    output: [Int], size: [Int], stride: [Int], padding: [Int], dilation: [Int]
  ) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let window = foldWindow(output, size, stride, padding, dilation)
    let value = combiningWindows(
      output: output, size: size, stride: stride, padding: padding, dilation: dilation)
    let (source, out) = (shape, value.shape)
    return (value, { v in
      v.expanded(to: out).reshaped(to: window.input).extracted(window).reshaped(to: source)
    })
  }
}

// MARK: - Convolution

/// The shared forward pass: `weight` is `[product of size * inputs / groups, outputs]`, with
/// the outputs of each group together.
@differentiable(reverse, wrt: (input, weight))
func convolved(
  _ input: Tensor<Float>, weight: Tensor<Float>, size: [Int], stride: [Int], padding: [Int],
  dilation: [Int], groups: Int
) -> Tensor<Float> {
  if groups == 1 {
    return convolvedGroup(
      input, weight: weight, size: size, stride: stride, padding: padding, dilation: dilation)
  }
  let channels = withoutDerivative(at: input.shape[input.rank - 1] / groups)
  let outputs = withoutDerivative(at: weight.shape[1] / groups)
  var result = convolvedGroup(
    input.slice(0..<channels, axis: -1), weight: weight.slice(0..<outputs, axis: 1), size: size,
    stride: stride, padding: padding, dilation: dilation)
  for group in 1..<withoutDerivative(at: groups) {
    let next = convolvedGroup(
      input.slice(group * channels..<(group + 1) * channels, axis: -1),
      weight: weight.slice(group * outputs..<(group + 1) * outputs, axis: 1), size: size,
      stride: stride, padding: padding, dilation: dilation)
    result = result.concatenated(with: next, axis: -1)
  }
  return result
}

@differentiable(reverse, wrt: (input, weight))
private func convolvedGroup(
  _ input: Tensor<Float>, weight: Tensor<Float>, size: [Int], stride: [Int], padding: [Int],
  dilation: [Int]
) -> Tensor<Float> {
  let windows = input.windows(size: size, stride: stride, padding: padding, dilation: dilation)
  let shape = withoutDerivative(at: windows.shape)
  let places = withoutDerivative(at: Array(shape[..<(input.rank - 1)]))
  let flat = windows.reshaped(
    to: withoutDerivative(at: [elementCount(places), elementCount(shape) / elementCount(places)]))
  let outputs = withoutDerivative(at: places + [weight.shape[1]])
  return matmul(flat, weight).reshaped(to: outputs)
}

/// The shared transposed pass: `weight` is `[inputs, product of size * outputs / groups]`.
@differentiable(reverse, wrt: (input, weight))
func transposeConvolved(
  _ input: Tensor<Float>, weight: Tensor<Float>, size: [Int], stride: [Int], padding: [Int],
  outputPadding: [Int], dilation: [Int], groups: Int
) -> Tensor<Float> {
  let channels = withoutDerivative(at: input.shape[input.rank - 1] / groups)
  var result = transposeConvolvedGroup(
    input.slice(0..<channels, axis: -1), weight: weight.slice(0..<channels, axis: 0), size: size,
    stride: stride, padding: padding, outputPadding: outputPadding, dilation: dilation)
  for group in 1..<withoutDerivative(at: groups) {
    let range = withoutDerivative(at: group * channels..<(group + 1) * channels)
    let next = transposeConvolvedGroup(
      input.slice(range, axis: -1), weight: weight.slice(range, axis: 0), size: size,
      stride: stride, padding: padding, outputPadding: outputPadding, dilation: dilation)
    result = result.concatenated(with: next, axis: -1)
  }
  return result
}

@differentiable(reverse, wrt: (input, weight))
private func transposeConvolvedGroup(
  _ input: Tensor<Float>, weight: Tensor<Float>, size: [Int], stride: [Int], padding: [Int],
  outputPadding: [Int], dilation: [Int]
) -> Tensor<Float> {
  let shape = withoutDerivative(at: input.shape)
  let count = withoutDerivative(at: shape.count - 2)
  let places = withoutDerivative(at: Array(shape[..<(count + 1)]))
  let sizes = withoutDerivative(at: Array(spatial(size, count, fill: 1)[(3 - count)...]))
  let outputs = withoutDerivative(at: weight.shape[1] / elementCount(sizes))
  let output = withoutDerivative(
    at: transposedSizes(Array(places.dropFirst()), sizes, stride, padding, outputPadding, dilation))
  let flat = input.reshaped(to: withoutDerivative(at: [elementCount(places), shape[count + 1]]))
  return matmul(flat, weight)
    .reshaped(to: withoutDerivative(at: places + sizes + [outputs]))
    .combiningWindows(
      output: output, size: size, stride: stride, padding: padding, dilation: dilation)
}

private func transposedSizes(
  _ input: [Int], _ size: [Int], _ stride: [Int], _ padding: [Int], _ outputPadding: [Int],
  _ dilation: [Int]
) -> [Int] {
  func at(_ list: [Int], _ axis: Int) -> Int { list.count == 1 ? list[0] : list[axis] }
  return input.indices.map { axis in
    precondition(
      at(outputPadding, axis) < max(at(stride, axis), at(dilation, axis)),
      "output padding must be smaller than the stride or the dilation")
    return (input[axis] - 1) * at(stride, axis) - 2 * at(padding, axis)
      + at(dilation, axis) * (size[axis] - 1) + at(outputPadding, axis) + 1
  }
}

private func initialWeight(
  _ shape: [Int], fanIn: Int, fanOut: Int, using generator: inout SeededGenerator
) -> Tensor<Float> {
  let limit = (6 / Double(fanIn + fanOut)).squareRoot()
  return .randomUniform(shape, low: -limit, high: limit, using: &generator)
}

/// A convolution over `[batch, length, channels]`.
@Model
public struct Conv1D: Layer {
  /// `[size * inputs / groups, outputs]`.
  public var weight: Tensor<Float>
  public var bias: Tensor<Float>
  @noDerivative public let size: Int
  @noDerivative public let stride: Int
  @noDerivative public let padding: Int
  @noDerivative public let dilation: Int
  @noDerivative public let groups: Int
  @noDerivative public let activation: Activation

  public init(
    inputs: Int, outputs: Int, size: Int, stride: Int = 1, padding: Int = 0, dilation: Int = 1,
    groups: Int = 1, activation: Activation = .identity, using generator: inout SeededGenerator
  ) {
    precondition(inputs % groups == 0 && outputs % groups == 0, "channels do not split into groups")
    weight = initialWeight(
      [size * inputs / groups, outputs], fanIn: size * inputs / groups,
      fanOut: size * outputs / groups, using: &generator)
    bias = .zeros([outputs])
    (self.size, self.stride, self.padding, self.dilation) = (size, stride, padding, dilation)
    self.groups = groups
    self.activation = activation
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    precondition(input.rank == 3, "Conv1D needs [batch, length, channels]")
    return activation(
      convolved(
        input, weight: weight, size: [size], stride: [stride], padding: [padding],
        dilation: [dilation], groups: groups) + bias)
  }
}

/// A 2D convolution over `[batch, height, width, channels]`.
@Model
public struct Conv2D: Layer {
  /// `[kernel * kernel * inputs / groups, outputs]`.
  public var weight: Tensor<Float>
  public var bias: Tensor<Float>
  @noDerivative public let size: Int
  @noDerivative public let stride: Int
  @noDerivative public let padding: Int
  @noDerivative public let dilation: Int
  @noDerivative public let groups: Int
  @noDerivative public let activation: Activation

  public init(
    inputs: Int, outputs: Int, size: Int, stride: Int = 1, padding: Int = 0, dilation: Int = 1,
    groups: Int = 1, activation: Activation = .identity, using generator: inout SeededGenerator
  ) {
    precondition(inputs % groups == 0 && outputs % groups == 0, "channels do not split into groups")
    weight = initialWeight(
      [size * size * inputs / groups, outputs], fanIn: size * size * inputs / groups,
      fanOut: size * size * outputs / groups, using: &generator)
    bias = .zeros([outputs])
    (self.size, self.stride, self.padding, self.dilation) = (size, stride, padding, dilation)
    self.groups = groups
    self.activation = activation
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    precondition(input.rank == 4, "Conv2D needs [batch, height, width, channels]")
    return activation(
      convolved(
        input, weight: weight, size: [size], stride: [stride], padding: [padding],
        dilation: [dilation], groups: groups) + bias)
  }
}

/// A 3D convolution over `[batch, depth, height, width, channels]`.
@Model
public struct Conv3D: Layer {
  /// `[size * size * size * inputs / groups, outputs]`.
  public var weight: Tensor<Float>
  public var bias: Tensor<Float>
  @noDerivative public let size: Int
  @noDerivative public let stride: Int
  @noDerivative public let padding: Int
  @noDerivative public let dilation: Int
  @noDerivative public let groups: Int
  @noDerivative public let activation: Activation

  public init(
    inputs: Int, outputs: Int, size: Int, stride: Int = 1, padding: Int = 0, dilation: Int = 1,
    groups: Int = 1, activation: Activation = .identity, using generator: inout SeededGenerator
  ) {
    precondition(inputs % groups == 0 && outputs % groups == 0, "channels do not split into groups")
    let window = size * size * size
    weight = initialWeight(
      [window * inputs / groups, outputs], fanIn: window * inputs / groups,
      fanOut: window * outputs / groups, using: &generator)
    bias = .zeros([outputs])
    (self.size, self.stride, self.padding, self.dilation) = (size, stride, padding, dilation)
    self.groups = groups
    self.activation = activation
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    precondition(input.rank == 5, "Conv3D needs [batch, depth, height, width, channels]")
    return activation(
      convolved(
        input, weight: weight, size: [size], stride: [stride], padding: [padding],
        dilation: [dilation], groups: groups) + bias)
  }
}

/// A transposed convolution over 1, 2 or 3 spatial axes: PyTorch's `ConvTranspose1d`,
/// `2d` and `3d`.
@Model
public struct ConvTranspose: Layer {
  /// `[inputs, product of the window * outputs / groups]`.
  public var weight: Tensor<Float>
  public var bias: Tensor<Float>
  @noDerivative public let size: [Int]
  @noDerivative public let stride: Int
  @noDerivative public let padding: Int
  @noDerivative public let outputPadding: Int
  @noDerivative public let dilation: Int
  @noDerivative public let groups: Int

  /// `size` has one entry per spatial axis, for example `[3, 3]` for images.
  public init(
    inputs: Int, outputs: Int, size: [Int], stride: Int = 1, padding: Int = 0,
    outputPadding: Int = 0, dilation: Int = 1, groups: Int = 1,
    using generator: inout SeededGenerator
  ) {
    precondition((1...3).contains(size.count), "the window needs 1 to 3 sizes")
    precondition(inputs % groups == 0 && outputs % groups == 0, "channels do not split into groups")
    let window = elementCount(size)
    weight = initialWeight(
      [inputs, window * outputs / groups], fanIn: window * inputs / groups,
      fanOut: window * outputs / groups, using: &generator)
    bias = .zeros([outputs])
    self.size = size
    (self.stride, self.padding, self.outputPadding) = (stride, padding, outputPadding)
    (self.dilation, self.groups) = (dilation, groups)
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    precondition(input.rank == size.count + 2, "expected \(size.count) spatial axes")
    return transposeConvolved(
      input, weight: weight, size: size, stride: [stride], padding: [padding],
      outputPadding: [outputPadding], dilation: [dilation], groups: groups) + bias
  }
}
