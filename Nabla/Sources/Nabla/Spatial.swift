// Padding, pooling, upsampling and shuffles for `[batch, spatial..., channels]`. Most are
// built on one operation that copies listed elements.

extension Tensor where Element: FloatingElement {
  /// A tensor of `newShape` whose element `i` is element `from[i]` of this one, counted in
  /// row-major order, or `fill` where `from[i]` is negative.
  @differentiable(reverse, wrt: self)
  public func gathered(_ from: [Int], shape newShape: [Int], fill: Element = 0) -> Tensor {
    precondition(from.count == elementCount(newShape), "need one index per element of \(newShape)")
    precondition(from.allSatisfy { $0 < count }, "an index is outside the tensor")
    if count > 0, let result = gpuGathered(from, shape: newShape, fill: fill) { return result }
    let values = self.values
    return Tensor(shape: newShape, values: from.map { $0 < 0 ? fill : values[$0] })
  }

  @derivative(of: gathered, wrt: self)
  @usableFromInline
  func vjpGathered(_ from: [Int], shape newShape: [Int], fill: Element) -> (
    value: Tensor, pullback: (Tensor) -> Tensor
  ) {
    let value = gathered(from, shape: newShape, fill: fill)
    let source = shape
    return (value, { v in
      let v = v.expanded(to: newShape)
      if v.count > 0, let result = v.gpuScattered(from, into: source) { return result }
      var result = [Element](repeating: 0, count: elementCount(source))
      for (value, index) in zip(v.values, from) where index >= 0 { result[index] += value }
      return Tensor(shape: source, values: result)
    })
  }

  /// Replaces `axis` with the entries listed in `positions`, -1 giving `fill`.
  @differentiable(reverse, wrt: self)
  public func selected(_ positions: [Int], axis: Int, fill: Element = 0) -> Tensor {
    let (from, newShape) = withoutDerivative(at: selection(positions, axis))
    return gathered(from, shape: newShape, fill: fill)
  }

  private func selection(_ positions: [Int], _ axis: Int) -> ([Int], [Int]) {
    let axis = normalized(axis: axis)
    let size = shape[axis]
    precondition(positions.allSatisfy { $0 < size }, "a position is outside axis \(axis)")
    let outer = elementCount(Array(shape[..<axis]))
    let inner = elementCount(Array(shape[(axis + 1)...]))
    var from: [Int] = []
    from.reserveCapacity(outer * positions.count * inner)
    for o in 0..<outer {
      for position in positions {
        for i in 0..<inner { from.append(position < 0 ? -1 : (o * size + position) * inner + i) }
      }
    }
    var newShape = shape
    newShape[axis] = positions.count
    return (from, newShape)
  }
}

// MARK: - Padding

public enum PaddingMode: Sendable, Equatable {
  /// Fills with one value; 0 is PyTorch's `ZeroPad`.
  case constant(Float)
  /// Mirrors the values without repeating the edge.
  case reflect
  /// Repeats the edge value.
  case replicate
  /// Wraps around to the other side.
  case circular
}

private func paddedPositions(_ size: Int, _ before: Int, _ after: Int, _ mode: PaddingMode) -> [Int] {
  precondition(before >= 0 && after >= 0, "padding cannot be negative")
  switch mode {
  case .reflect:
    precondition(before < size && after < size, "reflection needs padding smaller than \(size)")
  case .circular:
    precondition(before <= size && after <= size, "circular padding cannot exceed \(size)")
  case .replicate:
    precondition(size > 0, "nothing to replicate")
  case .constant:
    break
  }
  return (-before..<size + after).map { i in
    if i >= 0 && i < size { return i }
    switch mode {
    case .constant: return -1
    case .replicate: return i < 0 ? 0 : size - 1
    case .reflect: return i < 0 ? -i : 2 * size - 2 - i
    case .circular: return (i + size) % size
    }
  }
}

extension Tensor where Element: FloatingElement {
  /// Adds `[before, after]` to each spatial axis of `[batch, spatial..., channels]`, in the
  /// order the axes appear (PyTorch lists the last axis first).
  @differentiable(reverse, wrt: self)
  public func padded(_ amounts: [(Int, Int)], mode: PaddingMode = .constant(0)) -> Tensor {
    let (from, newShape, fill) = withoutDerivative(at: padding(amounts, mode))
    return gathered(from, shape: newShape, fill: fill)
  }

  private func padding(_ amounts: [(Int, Int)], _ mode: PaddingMode) -> ([Int], [Int], Element) {
    precondition(amounts.count == rank - 2, "need one pair per spatial axis of \(shape)")
    var fill: Element = 0
    if case .constant(let value) = mode { fill = Element(value) }
    var from = Array(0..<count)
    var newShape = shape
    for (index, (before, after)) in amounts.enumerated() {
      let axis = index + 1
      let size = newShape[axis]
      let positions = paddedPositions(size, before, after, mode)
      let outer = elementCount(Array(newShape[..<axis]))
      let inner = elementCount(Array(newShape[(axis + 1)...]))
      var next: [Int] = []
      next.reserveCapacity(outer * positions.count * inner)
      for o in 0..<outer {
        for position in positions {
          for i in 0..<inner {
            next.append(position < 0 ? -1 : from[(o * size + position) * inner + i])
          }
        }
      }
      from = next
      newShape[axis] = positions.count
    }
    return (from, newShape, fill)
  }
}

/// `x.padded(_:mode:)` as a layer.
@Model
public struct Padding: Layer {
  @noDerivative public let amounts: [(Int, Int)]
  @noDerivative public let mode: PaddingMode

  public init(_ amounts: [(Int, Int)], mode: PaddingMode = .constant(0)) {
    self.amounts = amounts
    self.mode = mode
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode _: Mode = .inference) -> Tensor<Float> {
    input.padded(amounts, mode: mode)
  }
}

// MARK: - Pooling

extension Tensor where Element: FloatingElement {
  /// `[batch, places..., window elements, channels]`.
  @differentiable(reverse)
  func pooledWindows(size: [Int], stride: [Int], padding: [Int], dilation: [Int]) -> Tensor {
    let windows = self.windows(size: size, stride: stride, padding: padding, dilation: dilation)
    let shape = withoutDerivative(at: windows.shape)
    let count = withoutDerivative(at: rank - 2)
    let flat = withoutDerivative(
      at: Array(shape[...count]) + [elementCount(Array(shape[(count + 1)..<(shape.count - 1)])), shape[shape.count - 1]])
    return windows.reshaped(to: flat)
  }

  private func spatialAmounts(_ value: [Int]) -> [(Int, Int)] {
    (0..<(rank - 2)).map { axis in
      let amount = value.count == 1 ? value[0] : value[axis]
      return (amount, amount)
    }
  }

  /// The largest value of each channel in each window. The stride defaults to the size.
  /// Padding counts as negative infinity.
  @differentiable(reverse)
  public func maxPool(
    size: [Int], stride: [Int]? = nil, padding: [Int] = [0], dilation: [Int] = [1]
  ) -> Tensor {
    var filled = self
    if withoutDerivative(at: padding.contains { $0 != 0 }) {
      let amounts = withoutDerivative(at: spatialAmounts(padding))
      filled = filled.padded(amounts, mode: .constant(-.infinity))
    }
    return filled.pooledWindows(size: size, stride: stride ?? size, padding: [0], dilation: dilation)
      .max(axis: withoutDerivative(at: rank - 1))
  }

  /// `maxPool2d` for `[batch, height, width, channels]`.
  @differentiable(reverse)
  public func maxPool2d(size: Int, stride: Int? = nil) -> Tensor {
    maxPool(size: [size], stride: [stride ?? size])
  }

  /// The mean of each window. With `countPadding` false, padding is left out of the mean.
  @differentiable(reverse)
  public func avgPool(
    size: [Int], stride: [Int]? = nil, padding: [Int] = [0], countPadding: Bool = true
  ) -> Tensor {
    let axis = withoutDerivative(at: rank - 1)
    let windows = pooledWindows(size: size, stride: stride ?? size, padding: padding, dilation: [1])
    if countPadding { return windows.mean(axes: [axis]) }
    let counts: Tensor = withoutDerivative(
      at: Tensor(shape: shape, repeating: 1)
        .pooledWindows(size: size, stride: stride ?? size, padding: padding, dilation: [1])
        .sum(axes: [axis]))
    return windows.sum(axes: [axis]) / counts
  }

  /// `(sum of x^p)^(1/p)` over each window. Negative sums have no real root for most `p`.
  @differentiable(reverse, wrt: self)
  public func lpPool(p: Element, size: [Int], stride: [Int]? = nil) -> Tensor {
    precondition(p > 0, "p must be positive")
    let axis = withoutDerivative(at: rank - 1)
    let windows = pooledWindows(size: size, stride: stride ?? size, padding: [0], dilation: [1])
    let powered = p == 2 ? windows * windows : windows.pow(p)
    let total = powered.sum(axes: [axis])
    return p == 2 ? total.sqrt() : total.pow(1 / p)
  }

  /// Replaces `axis` with one value per bin. A bin lists the positions it covers, -1 for
  /// none; all bins have the same length.
  @differentiable(reverse, wrt: self)
  private func reducedBins(_ bins: [[Int]], axis: Int, largest: Bool) -> Tensor {
    let width = withoutDerivative(at: bins[0].count)
    let chosen = selected(withoutDerivative(at: bins.flatMap { $0 }), axis: axis)
    var apart = withoutDerivative(at: shape)
    apart[axis] = withoutDerivative(at: bins.count)
    apart.insert(width, at: axis + 1)
    let grouped = chosen.reshaped(to: apart)
    var merged = apart
    merged.remove(at: axis + 1)
    if largest { return grouped.max(axis: axis + 1).reshaped(to: merged) }
    let counts: Tensor = withoutDerivative(at: binSizes(bins, axis))
    return grouped.sum(axes: [axis + 1]).reshaped(to: merged) / counts
  }

  private func binSizes(_ bins: [[Int]], _ axis: Int) -> Tensor {
    var shape = Array(repeating: 1, count: rank)
    shape[axis] = bins.count
    return Tensor(shape: shape, values: bins.map { Element($0.filter { $0 >= 0 }.count) })
  }

  /// Pools each spatial axis into `output` bins of nearly equal size.
  @differentiable(reverse, wrt: self)
  private func adaptivePooled(_ output: [Int], largest: Bool) -> Tensor {
    precondition(output.count == rank - 2 && output.allSatisfy { $0 > 0 }, "bad output \(output)")
    var result = self
    for axis in 0..<withoutDerivative(at: output.count) {
      result = result.adaptiveStep(axis: axis + 1, output: output[axis], largest: largest)
    }
    return result
  }

  @differentiable(reverse, wrt: self)
  private func adaptiveStep(axis: Int, output: Int, largest: Bool) -> Tensor {
    let bins = withoutDerivative(at: adaptiveBins(shape[axis], output, largest: largest))
    return reducedBins(bins, axis: axis, largest: largest)
  }

  @differentiable(reverse, wrt: self)
  public func adaptiveAvgPool(output: [Int]) -> Tensor { adaptivePooled(output, largest: false) }

  @differentiable(reverse, wrt: self)
  public func adaptiveMaxPool(output: [Int]) -> Tensor { adaptivePooled(output, largest: true) }

  /// For `maxUnpool`: where in its channel's spatial grid each window's maximum was.
  public func maxPoolIndices(size: [Int], stride: [Int]? = nil) -> Tensor<Int32> {
    let window = self.window(size, stride ?? size, [0], [1])
    let offsets = window.offsets()
    let values = self.values
    let channels = window.input[4]
    let perBatch = elementCount(Array(window.input[1...3]))
    let taken = elementCount(window.size)
    let places = window.input[0] * elementCount(window.places)
    var result: [Int32] = []
    for place in 0..<places {
      for c in 0..<channels {
        var best = offsets[place * taken * channels + c]
        for k in 1..<taken {
          let offset = offsets[(place * taken + k) * channels + c]
          if values[offset] > values[best] { best = offset }
        }
        result.append(Int32(best / channels % perBatch))
      }
    }
    return Tensor<Int32>(
      shape: [window.input[0]] + window.places[(3 - (rank - 2))...] + [channels], values: result)
  }

  /// Puts each value at the position `maxPoolIndices` gave, with zeros elsewhere.
  @differentiable(reverse, wrt: self)
  public func maxUnpool(_ indices: Tensor<Int32>, output: [Int]) -> Tensor {
    precondition(indices.shape == shape && output.count == rank - 2, "indices do not match")
    let (from, newShape) = withoutDerivative(at: unpooling(indices, output))
    return gathered(from, shape: newShape)
  }

  private func unpooling(_ indices: Tensor<Int32>, _ output: [Int]) -> ([Int], [Int]) {
    let (batch, channels) = (shape[0], shape[rank - 1])
    let grid = elementCount(output)
    let newShape = [batch] + output + [channels]
    var from = [Int](repeating: -1, count: elementCount(newShape))
    let perBatch = batch == 0 ? 0 : count / batch
    for (position, index) in indices.values.enumerated() {
      precondition(index >= 0 && index < grid, "index \(index) is outside \(output)")
      from[(position / perBatch * grid + Int(index)) * channels + position % channels] = position
    }
    return (from, newShape)
  }

  /// Max pooling to an `output` size that need not divide the input, with window starts
  /// chosen at random from `generator` (PyTorch's `FractionalMaxPool`).
  @differentiable(reverse, wrt: self)
  public func fractionalMaxPool(size: [Int], output: [Int], seed: UInt64) -> Tensor {
    precondition(output.count == rank - 2, "need one output size per spatial axis")
    let draws = withoutDerivative(at: uniformDraws(output.count, seed: seed))
    var result = self
    for axis in 0..<withoutDerivative(at: output.count) {
      let width = withoutDerivative(at: size.count == 1 ? size[0] : size[axis])
      result = result.fractionalStep(
        axis: axis + 1, width: width, output: output[axis], draw: draws[axis])
    }
    return result
  }

  @differentiable(reverse, wrt: self)
  private func fractionalStep(axis: Int, width: Int, output: Int, draw: Double) -> Tensor {
    let bins = withoutDerivative(
      at: fractionalStarts(shape[axis], width, output, draw).map { Array($0..<$0 + width) })
    return reducedBins(bins, axis: axis, largest: true)
  }
}

private func uniformDraws(_ count: Int, seed: UInt64) -> [Double] {
  var generator = SeededGenerator(seed: seed)
  return (0..<count).map { _ in Double.random(in: 0..<1, using: &generator) }
}

/// Short bins are filled by repeating their last position (max) or with nothing (mean).
private func adaptiveBins(_ size: Int, _ output: Int, largest: Bool) -> [[Int]] {
  let ranges = (0..<output).map { $0 * size / output..<(($0 + 1) * size + output - 1) / output }
  let width = ranges.map(\.count).max()!
  return ranges.map {
    Array($0) + Array(repeating: largest ? $0.upperBound - 1 : -1, count: width - $0.count)
  }
}

private func fractionalStarts(_ input: Int, _ width: Int, _ output: Int, _ draw: Double) -> [Int] {
  precondition(output > 0 && width > 0 && input >= width + output - 1, "output size \(output) is too large")
  if output == 1 { return [Int(draw * Double(input - width + 1))] }
  let step = Double(input - width) / Double(output - 1)
  var starts = (0..<output - 1).map { Int((Double($0) + draw) * step) - Int(draw * step) }
  starts.append(input - width)
  return starts
}

// MARK: - Upsampling

public enum Interpolation: Sendable, Equatable {
  case nearest
  /// Linear on 1 spatial axis, bilinear on 2, trilinear on 3.
  case linear(alignCorners: Bool = false)
}

extension Tensor where Element: FloatingElement {
  /// Resizes the spatial axes of `[batch, spatial..., channels]` to `size`.
  @differentiable(reverse, wrt: self)
  public func upsampled(to size: [Int], mode: Interpolation = .nearest) -> Tensor {
    precondition(size.count == rank - 2 && size.allSatisfy { $0 > 0 }, "bad size \(size)")
    var result = self
    for axis in 0..<withoutDerivative(at: size.count) {
      result = result.resized(axis: axis + 1, to: size[axis], mode: mode)
    }
    return result
  }

  @differentiable(reverse, wrt: self)
  private func resized(axis: Int, to target: Int, mode: Interpolation) -> Tensor {
    let source = withoutDerivative(at: shape[axis])
    switch mode {
    case .nearest:
      return selected((0..<target).map { $0 * source / target }, axis: axis)
    case .linear(let alignCorners):
      let parts: ([Int], [Int], Tensor) = withoutDerivative(
        at: interpolation(source, target, alignCorners, axis, rank))
      let (low, high, weight) = parts
      let keep: Tensor = withoutDerivative(at: Tensor(1) - weight)
      return selected(low, axis: axis) * keep + selected(high, axis: axis) * weight
    }
  }
}

/// The two neighbours of each output position and the share of the second.
private func interpolation<Element: FloatingElement>(
  _ source: Int, _ target: Int, _ alignCorners: Bool, _ axis: Int, _ rank: Int
) -> ([Int], [Int], Tensor<Element>) {
  var low: [Int] = [], high: [Int] = [], weights: [Element] = []
  for i in 0..<target {
    let position =
      alignCorners
      ? (target == 1 ? 0 : Double(i) * Double(source - 1) / Double(target - 1))
      : max(0, (Double(i) + 0.5) * Double(source) / Double(target) - 0.5)
    let first = min(Int(position), source - 1)
    low.append(first)
    high.append(min(first + 1, source - 1))
    weights.append(Element(position - Double(first)))
  }
  var shape = Array(repeating: 1, count: rank)
  shape[axis] = target
  return (low, high, Tensor(shape: shape, values: weights))
}

/// `x.upsampled(to:mode:)` by a whole number of times, as a layer.
@Model
public struct Upsample: Layer {
  @noDerivative public let scale: Int
  @noDerivative public let mode: Interpolation

  public init(scale: Int, mode: Interpolation = .nearest) {
    self.scale = scale
    self.mode = mode
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode _: Mode = .inference) -> Tensor<Float> {
    let size = withoutDerivative(at: input.shape.dropFirst().dropLast().map { $0 * scale })
    return input.upsampled(to: size, mode: mode)
  }
}

// MARK: - Shuffles

extension Tensor where Element: FloatingElement {
  /// `[batch, h, w, c * r * r]` to `[batch, h * r, w * r, c]`.
  @differentiable(reverse)
  public func pixelShuffled(_ factor: Int) -> Tensor {
    let s = withoutDerivative(at: shape)
    precondition(s.count == 4 && s[3] % (factor * factor) == 0, "cannot shuffle \(s) by \(factor)")
    let channels = withoutDerivative(at: s[3] / (factor * factor))
    return reshaped(to: [s[0], s[1], s[2], channels, factor, factor])
      .transposed([0, 1, 4, 2, 5, 3])
      .reshaped(to: [s[0], s[1] * factor, s[2] * factor, channels])
  }

  /// The reverse of `pixelShuffled`.
  @differentiable(reverse)
  public func pixelUnshuffled(_ factor: Int) -> Tensor {
    let s = withoutDerivative(at: shape)
    precondition(
      s.count == 4 && s[1] % factor == 0 && s[2] % factor == 0, "cannot unshuffle \(s)")
    let (height, width) = withoutDerivative(at: (s[1] / factor, s[2] / factor))
    return reshaped(to: [s[0], height, factor, width, factor, s[3]])
      .transposed([0, 1, 3, 5, 2, 4])
      .reshaped(to: [s[0], height, width, s[3] * factor * factor])
  }

  /// Interleaves the channels of `groups` groups.
  @differentiable(reverse)
  public func channelShuffled(groups: Int) -> Tensor {
    let s = withoutDerivative(at: shape)
    let channels = withoutDerivative(at: s[s.count - 1])
    precondition(channels % groups == 0, "\(channels) channels do not split into \(groups) groups")
    let outer = withoutDerivative(at: elementCount(Array(s.dropLast())))
    return reshaped(to: [outer, groups, channels / groups]).transposed([0, 2, 1]).reshaped(to: s)
  }
}
