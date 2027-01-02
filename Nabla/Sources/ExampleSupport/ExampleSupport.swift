// What the example programs share: reading MNIST and saving image grids.
import CoreGraphics
import Foundation
import ImageIO
import Nabla

/// MNIST images `[count, 28, 28, 1]` with pixels in 0...1, and their digits.
/// `prefix` is `train` or `t10k`. Exits with advice if the files are missing.
public func loadMNIST(_ prefix: String) -> LabeledDataset {
  let directory = URL(
    filePath: ProcessInfo.processInfo.environment["NABLA_MNIST"]
      ?? NSHomeDirectory() + "/Library/Caches/Nabla/mnist")
  guard
    let pixels = try? Data(contentsOf: directory.appending(path: "\(prefix)-images-idx3-ubyte")),
    let digits = try? Data(contentsOf: directory.appending(path: "\(prefix)-labels-idx1-ubyte")),
    digits.count > 8, pixels.count == 16 + (digits.count - 8) * 784
  else {
    print("MNIST is missing from \(directory.path). Run scripts/fetch-mnist first.")
    exit(1)
  }
  let count = digits.count - 8
  return LabeledDataset(
    inputs: Tensor(shape: [count, 28, 28, 1], values: pixels.dropFirst(16).map { Float($0) / 255 }),
    labels: Tensor<Int32>(shape: [count], values: digits.dropFirst(8).map { Int32($0) }))
}

/// The folder an example writes to: `NABLA_OUTPUT`, or `name`. Creates it.
public func outputDirectory(_ name: String) throws -> URL {
  let url = URL(filePath: ProcessInfo.processInfo.environment["NABLA_OUTPUT"] ?? name)
  try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
  return url
}

/// Writes `[count, height, width, 1]` or `[..., 3]` as a PNG grid, like torchvision's
/// `save_image`. With `normalize`, the smallest value is black and the largest white;
/// otherwise 0 is black and 1 is white.
public func saveImages(
  _ images: Tensor<Float>, to url: URL, columns: Int = 8, normalize: Bool = false
) throws {
  let (count, height, width) = (images.shape[0], images.shape[1], images.shape[2])
  let channels = images.shape[3]
  let values = images.values
  let low = normalize ? values.min()! : 0
  let span = normalize ? max(values.max()! - low, 1e-5) : 1
  let rows = (count + columns - 1) / columns
  let gap = 2
  let (w, h) = (columns * (width + gap) + gap, rows * (height + gap) + gap)
  var pixels = [UInt8](repeating: 0, count: w * h * 4)
  for i in 0..<count {
    let (left, top) = (gap + i % columns * (width + gap), gap + i / columns * (height + gap))
    for y in 0..<height {
      for x in 0..<width {
        for c in 0..<3 {
          let value = (values[((i * height + y) * width + x) * channels + c % channels] - low) / span
          pixels[((top + y) * w + left + x) * 4 + c] = UInt8(min(max(value, 0), 1) * 255 + 0.5)
        }
      }
    }
  }
  let provider = CGDataProvider(data: Data(pixels) as CFData)!
  let image = CGImage(
    width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
    space: CGColorSpaceCreateDeviceRGB(),
    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
    provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
  let file = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
  CGImageDestinationAddImage(file, image, nil)
  guard CGImageDestinationFinalize(file) else { throw CocoaError(.fileWriteUnknown) }
}

/// Draws each series as a line, solid for its first `known` points and dashed after them,
/// with values from -`limit` to `limit`.
public func savePlot(_ series: [[Float]], known: Int, limit: Float = 1.2, to url: URL) throws {
  let (width, height) = (1200, 400)
  let context = CGContext(
    data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpaceCreateDeviceRGB(),
    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
  context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
  context.fill(CGRect(x: 0, y: 0, width: width, height: height))
  let colors: [(CGFloat, CGFloat, CGFloat)] = [(0.85, 0.1, 0.1), (0.1, 0.6, 0.1), (0.1, 0.2, 0.85)]
  for (index, values) in series.enumerated() {
    let (r, g, b) = colors[index % colors.count]
    context.setStrokeColor(CGColor(red: r, green: g, blue: b, alpha: 1))
    context.setLineWidth(2)
    let points = values.enumerated().map { i, value in
      CGPoint(
        x: CGFloat(i) * CGFloat(width) / CGFloat(values.count - 1),
        y: CGFloat(height) * CGFloat(0.5 + min(max(value / limit, -1), 1) / 2))
    }
    context.setLineDash(phase: 0, lengths: [])
    context.addLines(between: Array(points.prefix(known)))
    context.strokePath()
    context.setLineDash(phase: 0, lengths: [6, 4])
    context.addLines(between: Array(points.dropFirst(known - 1)))
    context.strokePath()
  }
  let file = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
  CGImageDestinationAddImage(file, context.makeImage()!, nil)
  guard CGImageDestinationFinalize(file) else { throw CocoaError(.fileWriteUnknown) }
}
