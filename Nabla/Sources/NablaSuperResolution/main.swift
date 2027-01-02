// github.com/pytorch/examples/super_resolution: a four layer network with a sub-pixel (pixel
// shuffle) layer that enlarges the luminance of an image, trained on BSDS300.
//
//   scripts/swiftw run NablaSuperResolution -c release      # NABLA_EPOCHS, default 2
//
// NABLA_STEPS stops each training epoch after that many batches, for a quick try.
// NABLA_UPSCALE is the upscale factor, default 3 (as in the example's README; the program
// there has no default). NABLA_BSDS is the folder holding `train` and `test`.
//
// super_resolve.py: set NABLA_IMAGE to an image and NABLA_MODEL to saved weights to enlarge
// that image without training.
//
// One difference from the example: torchvision's `Resize` makes the small inputs with
// bilinear filtering; here they are made with PIL's bicubic filter.
import CoreGraphics
import ExampleSupport
import Foundation
import ImageIO
import Nabla

useGPUByDefault()

// MARK: - Images

/// One channel of an image, values 0...255.
struct Plane {
  var width: Int
  var height: Int
  var pixels: [Float]

  /// The middle `size` by `size` pixels, as torchvision's `CenterCrop`.
  func centerCropped(_ size: Int) -> Plane {
    precondition(width >= size && height >= size, "a \(width)x\(height) image is too small")
    let left = Int((Double(width - size) / 2).rounded(.toNearestOrEven))
    let top = Int((Double(height - size) / 2).rounded(.toNearestOrEven))
    var result = [Float]()
    result.reserveCapacity(size * size)
    for y in top..<top + size {
      result += pixels[y * width + left..<y * width + left + size]
    }
    return Plane(width: size, height: size, pixels: result)
  }

  /// Bicubic resizing as PIL does it: across, then down, widening the filter when shrinking,
  /// with each pass rounded to whole values.
  func resized(width newWidth: Int, height newHeight: Int) -> Plane {
    let across = filters(from: width, to: newWidth)
    var middle = [Float](repeating: 0, count: newWidth * height)
    for y in 0..<height {
      for x in 0..<newWidth {
        var sum: Float = 0
        for (k, weight) in across[x].weights.enumerated() {
          sum += pixels[y * width + across[x].start + k] * weight
        }
        middle[y * newWidth + x] = min(max(sum.rounded(), 0), 255)
      }
    }
    let down = filters(from: height, to: newHeight)
    var result = [Float](repeating: 0, count: newWidth * newHeight)
    for y in 0..<newHeight {
      for x in 0..<newWidth {
        var sum: Float = 0
        for (k, weight) in down[y].weights.enumerated() {
          sum += middle[(down[y].start + k) * newWidth + x] * weight
        }
        result[y * newWidth + x] = min(max(sum.rounded(), 0), 255)
      }
    }
    return Plane(width: newWidth, height: newHeight, pixels: result)
  }

  /// For each new position, the first old position it reads and the weights from there.
  private func filters(from old: Int, to new: Int) -> [(start: Int, weights: [Float])] {
    let scale = Double(old) / Double(new)
    let stretch = max(scale, 1)
    let support = 2 * stretch
    func cubic(_ value: Double) -> Double {
      let x = abs(value)
      let a = -0.5
      if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
      if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
      return 0
    }
    return (0..<new).map { i in
      let center = (Double(i) + 0.5) * scale
      let first = max(Int(center - support + 0.5), 0)
      let end = min(Int(center + support + 0.5), old)
      let weights = (first..<end).map { cubic((Double($0) - center + 0.5) / stretch) }
      let total = weights.reduce(0, +)
      return (first, weights.map { Float($0 / total) })
    }
  }
}

/// An image as luminance and two colour differences (JPEG's full range YCbCr, as PIL).
struct YCbCr {
  var y: Plane
  var cb: Plane
  var cr: Plane

  init(y: Plane, cb: Plane, cr: Plane) {
    (self.y, self.cb, self.cr) = (y, cb, cr)
  }

  init(contentsOf url: URL) {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
    else {
      print("Cannot read the image \(url.path).")
      exit(1)
    }
    let (width, height) = (image.width, image.height)
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    bytes.withUnsafeMutableBytes { buffer in
      let context = CGContext(
        data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
        bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
      context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    }
    var luminance = [Float](repeating: 0, count: width * height)
    var blue = luminance
    var red = luminance
    for i in 0..<width * height {
      let r = Float(bytes[i * 4])
      let g = Float(bytes[i * 4 + 1])
      let b = Float(bytes[i * 4 + 2])
      luminance[i] = (0.299 * r + 0.587 * g + 0.114 * b).rounded()
      let cbValue: Float = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
      let crValue: Float = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
      blue[i] = min(max(cbValue.rounded(), 0), 255)
      red[i] = min(max(crValue.rounded(), 0), 255)
    }
    y = Plane(width: width, height: height, pixels: luminance)
    cb = Plane(width: width, height: height, pixels: blue)
    cr = Plane(width: width, height: height, pixels: red)
  }

  func centerCropped(_ size: Int) -> YCbCr {
    YCbCr(y: y.centerCropped(size), cb: cb.centerCropped(size), cr: cr.centerCropped(size))
  }

  func resized(width: Int, height: Int) -> YCbCr {
    YCbCr(
      y: y.resized(width: width, height: height), cb: cb.resized(width: width, height: height),
      cr: cr.resized(width: width, height: height))
  }

  /// Red, green and blue in 0...1, pixel by pixel.
  var rgb: [Float] {
    var result = [Float]()
    result.reserveCapacity(y.pixels.count * 3)
    for i in 0..<y.pixels.count {
      let (l, u, v) = (y.pixels[i], cb.pixels[i] - 128, cr.pixels[i] - 128)
      let r: Float = l + 1.402 * v
      let g: Float = l - 0.344136 * u - 0.714136 * v
      let b: Float = l + 1.772 * u
      for value in [r, g, b] { result.append(min(max(value.rounded(), 0), 255) / 255) }
    }
    return result
  }
}

// MARK: - Model

/// Weights as PyTorch's `init.orthogonal_` with a gain, and biases as `nn.Conv2d` draws them.
func orthogonalConvolution(
  _ inputs: Int, _ outputs: Int, size: Int, padding: Int, activation: Activation, gain: Float,
  using g: inout SeededGenerator
) -> Conv2D {
  var layer = Conv2D(
    inputs: inputs, outputs: outputs, size: size, padding: padding, activation: activation,
    using: &g)
  let (rows, columns) = (layer.weight.shape[0], layer.weight.shape[1])
  let draws: Tensor<Float> = .randomNormal([rows, columns], using: &g)
  // Orthonormal columns, or orthonormal rows when there are more columns than rows.
  let orthogonal =
    rows >= columns
    ? draws.orthogonalized() : draws.transposed().orthogonalized().transposed()
  layer.weight = orthogonal * gain
  let limit = 1 / Double(size * size * inputs).squareRoot()
  layer.bias = .randomUniform([outputs], low: -limit, high: limit, using: &g)
  return layer
}

@Model
struct Net: Layer {
  var conv1: Conv2D
  var conv2: Conv2D
  var conv3: Conv2D
  var conv4: Conv2D
  @noDerivative let upscale: Int

  init(upscale: Int, using g: inout SeededGenerator) {
    let gain = Float(2).squareRoot()
    conv1 = orthogonalConvolution(
      1, 64, size: 5, padding: 2, activation: .relu, gain: gain, using: &g)
    conv2 = orthogonalConvolution(
      64, 64, size: 3, padding: 1, activation: .relu, gain: gain, using: &g)
    conv3 = orthogonalConvolution(
      64, 32, size: 3, padding: 1, activation: .relu, gain: gain, using: &g)
    conv4 = orthogonalConvolution(
      32, upscale * upscale, size: 3, padding: 1, activation: .identity, gain: 1, using: &g)
    self.upscale = upscale
  }

  /// `[batch, h, w, 1]` to `[batch, h * upscale, w * upscale, 1]`.
  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let hidden = conv3(conv2(conv1(input, mode: mode), mode: mode), mode: mode)
    return conv4(hidden, mode: mode).pixelShuffled(upscale)
  }
}

// MARK: - Data

/// The small inputs `[count, crop / upscale, crop / upscale, 1]` and the targets
/// `[count, crop, crop, 1]`, both luminance in 0...1.
struct ImageSet {
  let files: [URL]
  let inputs: Tensor<Float>
  let targets: Tensor<Float>

  init(_ folder: URL, crop: Int, upscale: Int) {
    let found =
      (try? FileManager.default.contentsOfDirectory(
        at: folder, includingPropertiesForKeys: nil)) ?? []
    files = found.filter { ["png", "jpg", "jpeg"].contains($0.pathExtension) }
      .sorted { $0.lastPathComponent < $1.lastPathComponent }
    if files.isEmpty {
      print("No images in \(folder.path). Put BSDS300 there, or set NABLA_BSDS.")
      exit(1)
    }
    let small = crop / upscale
    var low = [Float]()
    var high = [Float]()
    low.reserveCapacity(files.count * small * small)
    high.reserveCapacity(files.count * crop * crop)
    for file in files {
      let target = YCbCr(contentsOf: file).y.centerCropped(crop)
      high += target.pixels.map { $0 / 255 }
      low += target.resized(width: small, height: small).pixels.map { $0 / 255 }
    }
    inputs = Tensor(shape: [files.count, small, small, 1], values: low)
    targets = Tensor(shape: [files.count, crop, crop, 1], values: high)
  }

  var count: Int { files.count }

  func batch(_ indices: [Int]) -> (input: Tensor<Float>, target: Tensor<Float>) {
    let rows = indices.map { Int32($0) }
    return (inputs.rows(rows), targets.rows(rows))
  }
}

/// The network's luminance for one small image, with the colours enlarged bicubically.
func superResolve(_ image: YCbCr, with model: Net) -> YCbCr {
  let (width, height) = (image.y.width, image.y.height)
  let input = Tensor<Float>(
    shape: [1, height, width, 1], values: image.y.pixels.map { $0 / 255 })
  let (newWidth, newHeight) = (width * model.upscale, height * model.upscale)
  // The example multiplies by 255, clips and truncates.
  let luminance = model(input).values.map { min(max($0 * 255, 0), 255).rounded(.down) }
  return YCbCr(
    y: Plane(width: newWidth, height: newHeight, pixels: luminance),
    cb: image.cb.resized(width: newWidth, height: newHeight),
    cr: image.cr.resized(width: newWidth, height: newHeight))
}

// MARK: - Training

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("SuperResolution")
nonisolated(unsafe) var globalStep = 0
let environment = ProcessInfo.processInfo.environment
let epochs = environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 2
let stepLimit = environment["NABLA_STEPS"].flatMap { Int($0) } ?? .max
let upscale = environment["NABLA_UPSCALE"].flatMap { Int($0) } ?? 3
let (batchSize, testBatchSize) = (64, 10)
// A batch of 64 at once would need several gigabytes for the convolution windows. The
// gradient is instead added up over pieces of this size, which gives the same step.
let pieceSize = 8
let output = try outputDirectory("super-resolution-output")

var generator = SeededGenerator(seed: 123)
var model = Net(upscale: upscale, using: &generator)

if let path = environment["NABLA_IMAGE"] {
  guard let weights = environment["NABLA_MODEL"] else {
    print("Set NABLA_MODEL to saved weights.")
    exit(1)
  }
  try model.loadWeights(from: URL(filePath: weights))
  let large = superResolve(YCbCr(contentsOf: URL(filePath: path)), with: model)
  let url = output.appending(path: "super_resolved.png")
  try saveImages(
    Tensor(shape: [1, large.y.height, large.y.width, 3], values: large.rgb), to: url, columns: 1)
  print("output image saved to \(url.path)")
  exit(0)
}

let images = URL(
  filePath: environment["NABLA_BSDS"]
    ?? NSHomeDirectory() + "/Library/Caches/Nabla/bsds300/BSDS300/images")
let crop = 256 - 256 % upscale
print("===> Loading datasets")
let train = ImageSet(images.appending(path: "train"), crop: crop, upscale: upscale)
let test = ImageSet(images.appending(path: "test"), crop: crop, upscale: upscale)

var optimizer = Adam(for: model, learningRate: 0.01)
var order = Array(0..<train.count)
let batches = (train.count + batchSize - 1) / batchSize
let steps = min(batches, stepLimit)
let clock = ContinuousClock()

print("device: \(Compute.device)")
for epoch in 1...epochs {
  let started = clock.now
  order.shuffle(using: &generator)
  var epochLoss: Float = 0
  var progress = ProgressBar("epoch \(epoch)/\(epochs)", total: steps)
  for step in 0..<steps {
    let indices = Array(order[step * batchSize..<min((step + 1) * batchSize, train.count)])
    var total: Net.TangentVector? = nil
    var pieces: [(Tensor<Float>, Float)] = []
    for start in stride(from: 0, to: indices.count, by: pieceSize) {
      let piece = Array(indices[start..<min(start + pieceSize, indices.count)])
      let (input, target) = train.batch(piece)
      let share = Float(piece.count) / Float(indices.count)
      let (value, gradient) = lossAndGradient(at: model) {
        mseLoss($0(input, mode: .training), target)
      }
      pieces.append((value, share))
      let part = gradient.scaled(by: share)
      if let sum = total { total = sum + part } else { total = part }
    }
    optimizer.update(&model, with: total!)
    let loss = pieces.reduce(0) { $0 + $1.0.item() * $1.1 }
    epochLoss += loss
    progress.log(
      String(format: "===> Epoch[%d](%d/%d): Loss: %.4f", epoch, step + 1, batches, loss))
    progress.advance(String(format: "loss %.4f", loss))
    globalStep += 1
    board.scalar("loss/train", loss, step: globalStep)
  }
  print(
    String(
      format: "===> Epoch %d Complete: Avg. Loss: %.4f", epoch, epochLoss / Float(steps)))

  var totalPSNR = 0.0
  var testBatches = 0
  for start in stride(from: 0, to: test.count, by: testBatchSize) {
    let (input, target) = test.batch(Array(start..<min(start + testBatchSize, test.count)))
    let error = mseLoss(model(input), target).item()
    totalPSNR += 10 * log10(1 / Double(error))
    testBatches += 1
  }
  print(String(format: "===> Avg. PSNR: %.4f dB", totalPSNR / Double(testBatches)))

  let checkpoint = output.appending(path: "model_epoch_\(epoch).weights")
  try model.saveWeights(to: checkpoint)
  print("Checkpoint saved to \(checkpoint.path) (\(clock.now - started))")
}

// The first test image: the small input (enlarged bicubically to the same size), the
// network's output and the original, side by side.
let original = YCbCr(contentsOf: test.files[0]).centerCropped(crop)
let small = original.resized(width: crop / upscale, height: crop / upscale)
let enlarged = small.resized(width: crop, height: crop)
let resolved = superResolve(small, with: model)
try saveImages(
  Tensor(shape: [3, crop, crop, 3], values: enlarged.rgb + resolved.rgb + original.rgb),
  to: output.appending(path: "input_output_target.png"), columns: 3)
print("Example saved to \(output.appending(path: "input_output_target.png").path)")
