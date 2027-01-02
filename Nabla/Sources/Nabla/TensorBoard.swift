// Writes the event files TensorBoard reads, like `torch.utils.tensorboard.SummaryWriter`.
// A file is a series of TFRecord frames, each holding one `Event` protocol buffer.

import CoreGraphics
import Foundation
import ImageIO

/// Logs training for TensorBoard:
///
///     let board = try SummaryWriter(logDirectory: URL(filePath: "runs/mnist"))
///     try board.addScalar("loss/train", loss, step: step)
///     try board.addHistogram("fc1/weight", model.fc1.weight, step: step)
///
/// Then run `tensorboard --logdir runs`. Each writer makes its own file, and every call
/// writes straight to it, so a run can be watched while it trains.
public final class SummaryWriter {
  public let file: URL
  private let handle: FileHandle

  public init(logDirectory: URL) throws {
    try FileManager.default.createDirectory(at: logDirectory, withIntermediateDirectories: true)
    let name = "events.out.tfevents.\(Int(Date().timeIntervalSince1970)).nabla-\(UUID().uuidString)"
    file = logDirectory.appending(path: name)
    try Data().write(to: file)
    handle = try FileHandle(forWritingTo: file)
    var event = event()
    event.string(3, "brain.Event:2")
    try write(event)
  }

  deinit { try? handle.close() }

  /// A point on a graph.
  public func addScalar(_ tag: String, _ value: Float, step: Int) throws {
    var summary = Message()
    summary.string(1, tag)
    summary.float(2, value)
    try add(summary, step: step)
  }

  /// How a tensor's values are spread, in `bins` equal ranges. Values that are not finite
  /// are left out.
  public func addHistogram(_ tag: String, _ values: Tensor<Float>, step: Int, bins: Int = 30)
    throws
  {
    precondition(bins > 0, "a histogram needs at least one bin")
    let finite = values.values.filter(\.isFinite).map(Double.init)
    guard let low = finite.min(), let high = finite.max() else { return }
    let width = high > low ? (high - low) / Double(bins) : 1
    var counts = [Double](repeating: 0, count: bins)
    for value in finite { counts[min(Int((value - low) / width), bins - 1)] += 1 }
    var histogram = Message()
    histogram.double(1, low)
    histogram.double(2, high)
    histogram.double(3, Double(finite.count))
    histogram.double(4, finite.reduce(0, +))
    histogram.double(5, finite.reduce(0) { $0 + $1 * $1 })
    histogram.doubles(6, (1...bins).map { low + width * Double($0) })
    histogram.doubles(7, counts)
    var summary = Message()
    summary.string(1, tag)
    summary.message(5, histogram)
    try add(summary, step: step)
  }

  /// An image of `[height, width]` or `[height, width, channels]` with 1 or 3 channels and
  /// values from 0 (black) to 1 (full).
  public func addImage(_ tag: String, _ image: Tensor<Float>, step: Int) throws {
    let shape = image.shape
    precondition(shape.count == 2 || shape.count == 3, "need [height, width, channels]: \(shape)")
    let (height, width) = (shape[0], shape[1])
    let channels = shape.count == 3 ? shape[2] : 1
    precondition(channels == 1 || channels == 3, "an image has 1 or 3 channels, not \(channels)")
    var encoded = Message()
    encoded.integer(1, height)
    encoded.integer(2, width)
    encoded.integer(3, channels)
    encoded.bytes(4, try png(image.values, height: height, width: width, channels: channels))
    var summary = Message()
    summary.string(1, tag)
    summary.message(4, encoded)
    try add(summary, step: step)
  }

  private func png(_ values: [Float], height: Int, width: Int, channels: Int) throws -> Data {
    let pixels = values.map { UInt8($0.isNaN ? 0 : min(max($0, 0), 1) * 255 + 0.5) }
    let space = channels == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateDeviceRGB()
    let data = NSMutableData()
    guard let provider = CGDataProvider(data: Data(pixels) as CFData),
      let picture = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8 * channels,
        bytesPerRow: width * channels, space: space, bitmapInfo: CGBitmapInfo(rawValue: 0),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
      let destination = CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil)
    else { throw CocoaError(.fileWriteUnknown) }
    CGImageDestinationAddImage(destination, picture, nil)
    guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
    return data as Data
  }

  /// An `Event` with the time set.
  private func event() -> Message {
    var event = Message()
    event.double(1, Date().timeIntervalSince1970)
    return event
  }

  private func add(_ value: Message, step: Int) throws {
    var summary = Message()
    summary.message(1, value)
    var event = event()
    event.integer(2, step)
    event.message(5, summary)
    try write(event)
  }

  /// A TFRecord frame: the length, its checksum, the data and the data's checksum.
  private func write(_ event: Message) throws {
    var length = Message()
    length.little(UInt64(event.data.count))
    var frame = length.data
    var check = Message()
    check.little(maskedCRC32C(length.data))
    frame.append(check.data)
    frame.append(event.data)
    var tail = Message()
    tail.little(maskedCRC32C(event.data))
    frame.append(tail.data)
    try handle.write(contentsOf: frame)
  }
}

/// A protocol buffer message being encoded.
private struct Message {
  var data = Data()

  mutating func little<T: FixedWidthInteger>(_ value: T) {
    withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
  }

  private mutating func varint(_ value: UInt64) {
    var value = value
    while value >= 128 {
      data.append(UInt8(value & 127) | 128)
      value >>= 7
    }
    data.append(UInt8(value))
  }

  /// A field's number and wire type: 0 varint, 1 eight bytes, 2 length first, 5 four bytes.
  private mutating func key(_ field: Int, _ type: Int) { varint(UInt64(field << 3 | type)) }

  mutating func integer(_ field: Int, _ value: Int) {
    key(field, 0)
    varint(UInt64(bitPattern: Int64(value)))
  }

  mutating func double(_ field: Int, _ value: Double) {
    key(field, 1)
    little(value.bitPattern)
  }

  mutating func float(_ field: Int, _ value: Float) {
    key(field, 5)
    little(value.bitPattern)
  }

  mutating func bytes(_ field: Int, _ value: Data) {
    key(field, 2)
    varint(UInt64(value.count))
    data.append(value)
  }

  mutating func string(_ field: Int, _ value: String) { bytes(field, Data(value.utf8)) }

  mutating func message(_ field: Int, _ value: Message) { bytes(field, value.data) }

  /// A packed repeated field.
  mutating func doubles(_ field: Int, _ values: [Double]) {
    var packed = Message()
    for value in values { packed.little(value.bitPattern) }
    bytes(field, packed.data)
  }
}

private let crcTable: [UInt32] = (0..<256).map { byte in
  (0..<8).reduce(UInt32(byte)) { crc, _ in crc & 1 == 1 ? crc >> 1 ^ 0x82F6_3B78 : crc >> 1 }
}

/// CRC-32C (Castagnoli).
func crc32c(_ data: Data) -> UInt32 {
  ~data.reduce(~UInt32(0)) { crc, byte in crc >> 8 ^ crcTable[Int(UInt8(truncatingIfNeeded: crc) ^ byte)] }
}

/// TFRecord stores checksums rotated and offset.
private func maskedCRC32C(_ data: Data) -> UInt32 {
  let crc = crc32c(data)
  return (crc >> 15 | crc << 17) &+ 0xA282_EAD8
}
