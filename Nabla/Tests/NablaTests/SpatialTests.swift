import Nabla
import Testing

private func floats(_ shape: [Int], seed: UInt64 = 1) -> Tensor<Float> {
  var generator = SeededGenerator(seed: seed)
  return .randomUniform(shape, low: -1, high: 1, using: &generator)
}

/// Shuffled values at least 0.02 apart, so that a small step never changes which is largest.
private func distinct(_ shape: [Int]) -> Tensor<Float> {
  var generator = SeededGenerator(seed: 5)
  let count = shape.reduce(1, *)
  let values = (0..<count).map { Float($0 - count / 2) * 0.02 }.shuffled(using: &generator)
  return Tensor(shape: shape, values: values)
}

/// 0, 1, 2, ... in `shape`.
private func counting(_ shape: [Int]) -> Tensor<Float> {
  Tensor(shape: shape, values: (0..<shape.reduce(1, *)).map { Float($0) })
}

private func close(
  _ a: Tensor<Float>, _ b: [Float], _ tolerance: Float = 1e-5,
  sourceLocation: SourceLocation = #_sourceLocation
) {
  #expect(a.count == b.count, sourceLocation: sourceLocation)
  #expect(
    zip(a.values, b).allSatisfy { abs($0 - $1) <= tolerance }, "\(a.values) is not \(b)",
    sourceLocation: sourceLocation)
}

/// A 2D convolution written as plain loops.
private func naiveConv(
  _ x: Tensor<Float>, _ w: Tensor<Float>, size: Int, stride: Int, padding: Int, dilation: Int,
  groups: Int
) -> [Float] {
  let s = x.shape
  let outputs = w.shape[1]
  let (inPer, outPer) = (s[3] / groups, outputs / groups)
  let rows = (s[1] + 2 * padding - dilation * (size - 1) - 1) / stride + 1
  let columns = (s[2] + 2 * padding - dilation * (size - 1) - 1) / stride + 1
  var result: [Float] = []
  for b in 0..<s[0] {
    for r in 0..<rows {
      for c in 0..<columns {
        for o in 0..<outputs {
          var sum: Float = 0
          for i in 0..<size {
            for j in 0..<size {
              let y = r * stride + i * dilation - padding
              let z = c * stride + j * dilation - padding
              if y < 0 || y >= s[1] || z < 0 || z >= s[2] { continue }
              for k in 0..<inPer {
                sum += x[b, y, z, o / outPer * inPer + k] * w[(i * size + j) * inPer + k, o]
              }
            }
          }
          result.append(sum)
        }
      }
    }
  }
  return result
}

@Suite struct ConvolutionVariantTests {
  struct Settings: Sendable {
    let size, stride, padding, dilation, groups: Int
  }

  static let settings = [
    Settings(size: 3, stride: 1, padding: 0, dilation: 1, groups: 1),
    Settings(size: 3, stride: 2, padding: 1, dilation: 1, groups: 2),
    Settings(size: 2, stride: 1, padding: 2, dilation: 3, groups: 1),
    Settings(size: 3, stride: 3, padding: 1, dilation: 2, groups: 4),
  ]

  @Test(arguments: settings)
  func conv2DMatchesPlainLoops(s: Settings) {
    var generator = SeededGenerator(seed: 4)
    let layer = Conv2D(
      inputs: 4, outputs: 8, size: s.size, stride: s.stride, padding: s.padding,
      dilation: s.dilation, groups: s.groups, using: &generator)
    let x = floats([2, 7, 6, 4])
    let want = naiveConv(
      x, layer.weight, size: s.size, stride: s.stride, padding: s.padding, dilation: s.dilation,
      groups: s.groups)
    close(layer(x), want, 1e-4)
    // The same on the processor, whatever the default device is.
    Compute.$device.withValue(.cpu) { close(layer(x), want, 1e-4) }
    Compute.$device.withValue(.gpu) { close(layer(x), want, 1e-4) }
    checkLayerGradient(floats([1, 7, 6, 4])) { layer($0) }
    checkLayerGradient(layer.weight) { weight in
      var changed = layer
      changed.weight = weight
      return changed(floats([1, 7, 6, 4]))
    }
  }

  @Test func conv1DAnd3DMatchThe2DCases() {
    var generator = SeededGenerator(seed: 4)
    let one = Conv1D(
      inputs: 2, outputs: 3, size: 3, stride: 2, padding: 1, using: &generator)
    let x = floats([2, 8, 2])
    // A 1D convolution is a 2D one with height 1.
    let flat = x.reshaped(to: [2, 1, 8, 2]).windows(
      size: [1, 3], stride: [1, 2], padding: [0, 1])
    let want = matmul(flat.reshaped(to: [8, 6]), one.weight) + one.bias
    close(one(x), want.values)
    checkLayerGradient(x) { one($0) }

    var three = Conv3D(inputs: 2, outputs: 2, size: 2, groups: 2, using: &generator)
    three.weight = Tensor(shape: [8, 2], repeating: 1)
    let volume = floats([1, 3, 3, 3, 2])
    let out = three(volume)
    #expect(out.shape == [1, 2, 2, 2, 2])
    var sum: Float = 0
    for i in 0..<2 {
      for j in 0..<2 { for k in 0..<2 { sum += volume[0, i + 1, j + 1, k + 1, 1] } }
    }
    #expect(abs(out[0, 1, 1, 1, 1] - sum) < 1e-5)
    checkLayerGradient(volume) { three($0) }
  }

  /// A transposed convolution is the gradient of the convolution with the same weights.
  @Test(arguments: [(1, 0, 0, 1), (2, 1, 1, 1), (3, 0, 2, 2)])
  func transposeIsTheGradientOfConvolution(stride: Int, padding: Int, extra: Int, dilation: Int) {
    var generator = SeededGenerator(seed: 6)
    var forward = Conv2D(
      inputs: 2, outputs: 3, size: 3, stride: stride, padding: padding, dilation: dilation,
      using: &generator)
    forward.bias = .zeros([3])
    var back = ConvTranspose(
      inputs: 3, outputs: 2, size: [3, 3], stride: stride, padding: padding,
      outputPadding: extra, dilation: dilation, using: &generator)
    // Both store [window, narrow channels, wide channels] in their own order.
    back.weight = forward.weight.reshaped(to: [9, 2, 3]).transposed([2, 0, 1])
      .reshaped(to: [3, 18])
    let y = floats([2, 3, 3, 3], seed: 9)
    let transposed = back(y)
    let x = Tensor<Float>.zeros(transposed.shape)
    #expect(forward(x).shape == y.shape)
    let want = gradient(at: x) { (forward($0) * y).sum().item() }
    close(transposed, want.values, 1e-4)
    checkLayerGradient(floats([1, 3, 3, 3])) { back($0) }
  }

  @Test func groupedTransposeAndOtherRanks() {
    var generator = SeededGenerator(seed: 6)
    let grouped = ConvTranspose(
      inputs: 4, outputs: 2, size: [3], stride: 2, groups: 2, using: &generator)
    let x = floats([2, 4, 4])
    #expect(grouped(x).shape == [2, 9, 2])
    checkLayerGradient(x) { grouped($0) }
    let three = ConvTranspose(inputs: 2, outputs: 1, size: [2, 2, 2], stride: 2, using: &generator)
    #expect(three(floats([1, 2, 2, 2, 2])).shape == [1, 4, 4, 4, 1])
    checkLayerGradient(floats([1, 2, 2, 2, 2])) { three($0) }
  }

  @Test func foldAddsWindowsBack() {
    let x = counting([1, 4, 4, 1])
    let apart = x.windows(size: [2, 2], stride: [2])
    #expect(apart.combiningWindows(output: [4, 4], size: [2], stride: [2]) == x)
    // Overlapping windows add up.
    let ones = Tensor<Float>(shape: [1, 3, 3, 1], repeating: 1)
    let covered = ones.windows(size: [2, 2])
      .combiningWindows(output: [3, 3], size: [2])
    close(covered, [1, 2, 1, 2, 4, 2, 1, 2, 1])
    checkLayerGradient(floats([1, 2, 2, 2, 2, 1])) {
      $0.combiningWindows(output: [3, 3], size: [2])
    }
  }
}

@Suite(.serialized) struct PaddingAndPoolingTests {
  @Test func everyPaddingMode() {
    let x = Tensor<Float>(shape: [1, 4, 1], values: [1, 2, 3, 4])
    close(x.padded([(2, 2)]), [0, 0, 1, 2, 3, 4, 0, 0])
    close(x.padded([(1, 0)], mode: .constant(9)), [9, 1, 2, 3, 4])
    close(x.padded([(2, 2)], mode: .reflect), [3, 2, 1, 2, 3, 4, 3, 2])
    close(x.padded([(2, 1)], mode: .replicate), [1, 1, 1, 2, 3, 4, 4])
    close(x.padded([(2, 2)], mode: .circular), [3, 4, 1, 2, 3, 4, 1, 2])
    close(x.padded([(0, 0)]), [1, 2, 3, 4])
    let image = counting([1, 2, 2, 1])
    close(
      image.padded([(1, 0), (0, 1)], mode: .replicate), [0, 1, 1, 0, 1, 1, 2, 3, 3])
    #expect(Padding([(1, 1), (1, 1), (1, 1)])(floats([2, 2, 2, 2, 3])).shape == [2, 4, 4, 4, 3])
    for mode: PaddingMode in [.constant(0.5), .reflect, .replicate, .circular] {
      checkLayerGradient(floats([2, 3, 4, 2])) { $0.padded([(2, 1), (1, 2)], mode: mode) }
    }
  }

  @Test(arguments: [Device.cpu, .gpu])
  func gatheredCopiesAndScatters(device: Device) {
    Compute.$device.withValue(device) {
      let x = floats([3000])
      let from = (0..<5000).map { $0 % 7 == 0 ? -1 : ($0 * 11) % 3000 }
      let out = x.gathered(from, shape: [100, 50], fill: 2.5)
      #expect(out.values == from.map { $0 < 0 ? 2.5 : x.values[$0] })
      var uses = [Float](repeating: 0, count: 3000)
      for index in from where index >= 0 { uses[index] += 1 }
      let g = gradient(at: x) { $0.gathered(from, shape: [100, 50]).sum().item() }
      #expect(g.values == uses)
    }
  }

  @Test func maxAndAveragePooling() {
    let x = counting([1, 4, 4, 1])
    close(x.maxPool2d(size: 2), [5, 7, 13, 15])
    close(x.maxPool(size: [2]), [5, 7, 13, 15])
    close(x.maxPool(size: [3], stride: [2], padding: [1]), [5, 7, 13, 15])
    close(x.maxPool(size: [2], stride: [1], dilation: [2]), [10, 11, 14, 15])
    close(x.avgPool(size: [2]), [2.5, 4.5, 10.5, 12.5])
    close(x.avgPool(size: [2], stride: [4], padding: [1]), [0, 0.75, 3, 3.75])
    close(x.avgPool(size: [2], stride: [4], padding: [1], countPadding: false), [0, 3, 12, 15])
    close(
      counting([1, 2, 1]).avgPool(size: [2], stride: [1], padding: [1]), [0, 0.5, 0.5])
    close(
      counting([1, 2, 1]).avgPool(size: [2], stride: [1], padding: [1], countPadding: false),
      [0, 0.5, 1])
    #expect(floats([2, 5, 3]).maxPool(size: [2]).shape == [2, 2, 3])
    #expect(floats([2, 4, 4, 4, 3]).avgPool(size: [2]).shape == [2, 2, 2, 2, 3])
    // A negative input must beat the padding.
    close((x - Tensor(100)).maxPool(size: [2], stride: [2], padding: [1]), [-100, -98, -97, -92, -90, -89, -88, -86, -85])
    let filled = (x - Tensor(100)).maxPool(size: [2], stride: [2], padding: [1]).values
    let finite = filled.allSatisfy { $0.isFinite }
    #expect(finite)
    checkLayerGradient(distinct([2, 5, 5, 2])) { $0.maxPool(size: [3], stride: [2], padding: [1]) }
    checkLayerGradient(floats([2, 5, 5, 2])) {
      $0.avgPool(size: [3], stride: [2], padding: [1], countPadding: false)
    }
  }

  @Test func powerPooling() {
    let x = Tensor<Float>(shape: [1, 4, 1], values: [3, 4, 1, 1])
    close(x.lpPool(p: 2, size: [2]), [5, Float(2).squareRoot()])
    close(x.lpPool(p: 1, size: [2]), [7, 2])
    close(x.lpPool(p: 3, size: [4]), [93.cubeRoot])
    checkLayerGradient(floats([2, 4, 4, 2]) + Tensor(2)) { $0.lpPool(p: 2, size: [2]) }
    checkLayerGradient(floats([2, 4, 4, 2]) + Tensor(2)) { $0.lpPool(p: 3, size: [2]) }
  }

  @Test func adaptivePooling() {
    let x = counting([1, 5, 1])
    // Bins 0..<2, 1..<4, 3..<5.
    close(x.adaptiveAvgPool(output: [3]), [0.5, 2, 3.5])
    close(x.adaptiveMaxPool(output: [3]), [1, 3, 4])
    close(x.adaptiveAvgPool(output: [1]), [2])
    close(x.adaptiveAvgPool(output: [5]), [0, 1, 2, 3, 4])
    close(counting([1, 2, 1]).adaptiveMaxPool(output: [4]), [0, 0, 1, 1])
    close(counting([1, 4, 4, 1]).adaptiveAvgPool(output: [2, 2]), [2.5, 4.5, 10.5, 12.5])
    #expect(floats([2, 5, 6, 7, 3]).adaptiveMaxPool(output: [2, 3, 4]).shape == [2, 2, 3, 4, 3])
    checkLayerGradient(floats([2, 5, 7, 2])) { $0.adaptiveAvgPool(output: [3, 2]) }
    checkLayerGradient(distinct([2, 5, 7, 2])) { $0.adaptiveMaxPool(output: [3, 2]) }
  }

  @Test func unpoolingPutsMaximaBack() {
    let x = Tensor<Float>(shape: [2, 4, 2], values: [1, 8, 9, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 9])
    let indices = x.maxPoolIndices(size: [2])
    #expect(indices.values == [1, 0, 3, 3, 0, 1, 3, 3])
    let pooled = x.maxPool(size: [2])
    let back = pooled.maxUnpool(indices, output: [4])
    close(back, [0, 8, 9, 0, 0, 0, 5, 6, 7, 0, 0, 3, 0, 0, 6, 9])
    checkLayerGradient(pooled) { $0.maxUnpool(indices, output: [4]) }
    let image = floats([2, 4, 6, 3])
    let places = image.maxPoolIndices(size: [2])
    let restored = image.maxPool(size: [2]).maxUnpool(places, output: [4, 6])
    #expect(restored.maxPool(size: [2]) != Tensor(shape: [2, 2, 3, 3], repeating: 0))
    for (a, b) in zip(restored.values, image.values) { #expect(a == 0 || a == b) }
  }

  @Test func fractionalPooling() {
    let x = floats([2, 9, 11, 3])
    let out = x.fractionalMaxPool(size: [2], output: [4, 5], seed: 7)
    #expect(out.shape == [2, 4, 5, 3])
    #expect(out == x.fractionalMaxPool(size: [2], output: [4, 5], seed: 7))
    // The last window always ends at the last element.
    let ramp = counting([1, 10, 1])
    for seed: UInt64 in 0..<20 {
      let values = ramp.fractionalMaxPool(size: [2], output: [4], seed: seed).values
      #expect(values.count == 4 && values.last == 9 && values == values.sorted())
    }
    #expect(ramp.fractionalMaxPool(size: [10], output: [1], seed: 1).values == [9])
    checkLayerGradient(distinct([2, 9, 11, 3])) { $0.fractionalMaxPool(size: [2], output: [4, 5], seed: 7) }
  }

  @Test func upsampling() {
    let x = Tensor<Float>(shape: [1, 2, 1], values: [0, 3])
    close(x.upsampled(to: [4]), [0, 0, 3, 3])
    close(x.upsampled(to: [4], mode: .linear()), [0, 0.75, 2.25, 3])
    close(x.upsampled(to: [4], mode: .linear(alignCorners: true)), [0, 1, 2, 3])
    close(x.upsampled(to: [1], mode: .linear(alignCorners: true)), [0])
    close(counting([1, 4, 1]).upsampled(to: [2], mode: .linear()), [0.5, 2.5])
    let image = counting([1, 2, 2, 1])
    close(
      image.upsampled(to: [3, 3], mode: .linear(alignCorners: true)),
      [0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3])
    #expect(Upsample(scale: 3)(floats([2, 2, 3, 4])).shape == [2, 6, 9, 4])
    #expect(Upsample(scale: 2, mode: .linear())(floats([1, 2, 2, 2, 1])).shape == [1, 4, 4, 4, 1])
    checkLayerGradient(floats([2, 3, 4, 2])) { $0.upsampled(to: [5, 7], mode: .linear()) }
    checkLayerGradient(floats([2, 3, 4, 2])) { $0.upsampled(to: [6, 8]) }
  }

  @Test func shuffles() {
    let x = counting([1, 1, 1, 8])
    // Channel c * r * r + i * r + j goes to pixel (i, j) of channel c.
    close(x.pixelShuffled(2), [0, 4, 1, 5, 2, 6, 3, 7])
    let image = floats([2, 3, 4, 12])
    #expect(image.pixelShuffled(2).shape == [2, 6, 8, 3])
    #expect(image.pixelShuffled(2).pixelUnshuffled(2) == image)
    close(counting([1, 6]).channelShuffled(groups: 2), [0, 3, 1, 4, 2, 5])
    close(counting([1, 6]).channelShuffled(groups: 1), [0, 1, 2, 3, 4, 5])
    checkLayerGradient(floats([1, 2, 2, 4])) { $0.pixelShuffled(2) }
    checkLayerGradient(floats([1, 4, 4, 1])) { $0.pixelUnshuffled(2) }
    checkLayerGradient(floats([2, 2, 6])) { $0.channelShuffled(groups: 3) }
  }
}

extension Int {
  fileprivate var cubeRoot: Float {
    var value: Float = 1
    for _ in 0..<40 { value = (2 * value + Float(self) / (value * value)) / 3 }
    return value
  }
}
