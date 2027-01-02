import Foundation

// The safetensors format: the header's length as 8 little endian bytes, a JSON header that
// gives each tensor's type, shape and place, then the raw row-major values, with no gaps.
// https://github.com/huggingface/safetensors
//
// A file may come from anywhere, so every number in it is checked before it is used.

public enum SafeTensorsError: Error, CustomStringConvertible, Equatable {
  case damaged(String)
  case unsupportedType(String)
  case wrongType(name: String, type: String)
  case missing([String])
  case unused([String])
  case wrongShape(name: String, file: [Int], model: [Int])
  case duplicateName(String)

  public var description: String {
    switch self {
    case .damaged(let why): return "damaged safetensors file: \(why)"
    case .unsupportedType(let type): return "tensors of type \(type) are not supported"
    case .wrongType(let name, let type): return "'\(name)' has type \(type), which cannot be read this way"
    case .missing(let names): return "the file lacks \(names.joined(separator: ", "))"
    case .unused(let names): return "the model has no place for \(names.joined(separator: ", "))"
    case .wrongShape(let name, let file, let model):
      return "'\(name)' is \(file) in the file and \(model) in the model"
    case .duplicateName(let name): return "two tensors are called '\(name)'"
    }
  }
}

private let maximumHeaderBytes = 100_000_000

/// The element count of `shape`, or nil if it is negative or too large for an `Int`.
private func checkedCount(_ shape: [Int]) -> Int? {
  var count = 1
  for size in shape {
    let (product, overflow) = count.multipliedReportingOverflow(by: size)
    if size < 0 || overflow { return nil }
    count = product
  }
  return count
}

/// One tensor as it is stored: a type, a shape and raw little endian values.
public struct SafeTensor: Sendable, Equatable {
  public enum DType: String, Sendable, CaseIterable {
    case bool = "BOOL", u8 = "U8", i8 = "I8"
    case i16 = "I16", u16 = "U16", f16 = "F16", bf16 = "BF16"
    case i32 = "I32", u32 = "U32", f32 = "F32"
    case f64 = "F64", i64 = "I64", u64 = "U64"

    public var size: Int {
      switch self {
      case .bool, .u8, .i8: return 1
      case .i16, .u16, .f16, .bf16: return 2
      case .i32, .u32, .f32: return 4
      case .f64, .i64, .u64: return 8
      }
    }
  }

  public let dtype: DType
  public let shape: [Int]
  /// The values. When read from a file this is a view of the mapped file, not a copy.
  public let data: Data
  /// For error messages.
  fileprivate var name = ""

  public var count: Int { data.count / dtype.size }

  public init(dtype: DType, shape: [Int], data: Data) throws {
    guard let count = checkedCount(shape), count <= data.count, data.count == count * dtype.size
    else { throw SafeTensorsError.damaged("shape \(shape) does not fit \(data.count) bytes") }
    self.dtype = dtype
    self.shape = shape
    self.data = data
  }

  /// `Float`, `Float16`, `Double`, `Int32` and `Bool` tensors keep their type.
  public init<Element: TensorElement>(_ tensor: Tensor<Element>) {
    switch Element.self {
    case is Float.Type: dtype = .f32
    case is Float16.Type: dtype = .f16
    case is Double.Type: dtype = .f64
    case is Int32.Type: dtype = .i32
    case is Bool.Type: dtype = .bool
    default: preconditionFailure("safetensors has no type for \(Element.self)")
    }
    shape = tensor.shape
    data = tensor.values.withUnsafeBytes { Data($0) }
  }

  private func elements<Value: BitwiseCopyable>(_ type: Value.Type) -> [Value] {
    [Value](unsafeUninitializedCapacity: count) { buffer, initialized in
      if count > 0 { _ = data.copyBytes(to: buffer) }
      initialized = count
    }
  }

  /// A floating point tensor in any of `F32`, `F16`, `BF16` or `F64`, converted if needed.
  public func tensor<Element: FloatingElement>(of type: Element.Type = Float.self) throws
    -> Tensor<Element>
  {
    // The same type is copied as it is.
    if (dtype == .f32 && Element.self == Float.self) || (dtype == .f16 && Element.self == Float16.self)
      || (dtype == .f64 && Element.self == Double.self)
    {
      return Tensor(shape: shape, values: elements(Element.self))
    }
    // The conversions that published models need name their types, which keeps them fast when
    // this is called for a type the compiler has not specialized.
    if dtype == .bf16 {
      // A BF16 is the upper half of a Float. Float16 has more bits of precision, so the only
      // loss there is beyond its range.
      let bits = elements(UInt16.self)
      if Element.self == Float16.self {
        // The same type by the test above. A checked cast would look at every element.
        return Tensor(shape: shape, values: unsafeBitCast(narrow(bits), to: [Element].self))
      }
      let floats = widen(bits)
      if Element.self == Float.self {
        return Tensor(shape: shape, values: unsafeBitCast(floats, to: [Element].self))
      }
      return Tensor(shape: shape, values: floats.map { Element($0) })
    }
    switch dtype {
    case .f32: return Tensor(shape: shape, values: elements(Float.self).map { Element($0) })
    case .f64: return Tensor(shape: shape, values: elements(Double.self).map { Element($0) })
    case .f16:
      let floats = elements(Float16.self).map { Float($0) }
      return Tensor(shape: shape, values: floats.map { Element($0) })
    default: throw SafeTensorsError.wrongType(name: name, type: dtype.rawValue)
    }
  }

  /// Any integer type whose values all fit in `Int32`.
  public func integers() throws -> Tensor<Int32> {
    func narrowed<Value: BitwiseCopyable & FixedWidthInteger>(_ type: Value.Type) throws -> [Int32] {
      try elements(type).map {
        guard let value = Int32(exactly: $0) else {
          throw SafeTensorsError.wrongType(name: name, type: dtype.rawValue + " beyond Int32")
        }
        return value
      }
    }
    let values: [Int32]
    switch dtype {
    case .i32: values = elements(Int32.self)
    case .i8: values = try narrowed(Int8.self)
    case .u8: values = try narrowed(UInt8.self)
    case .i16: values = try narrowed(Int16.self)
    case .u16: values = try narrowed(UInt16.self)
    case .u32: values = try narrowed(UInt32.self)
    case .i64: values = try narrowed(Int64.self)
    case .u64: values = try narrowed(UInt64.self)
    default: throw SafeTensorsError.wrongType(name: name, type: dtype.rawValue)
    }
    return Tensor(shape: shape, values: values)
  }

  public func booleans() throws -> Tensor<Bool> {
    guard dtype == .bool else { throw SafeTensorsError.wrongType(name: name, type: dtype.rawValue) }
    return Tensor(shape: shape, values: data.map { $0 != 0 })
  }

  public static func == (lhs: SafeTensor, rhs: SafeTensor) -> Bool {
    lhs.dtype == rhs.dtype && lhs.shape == rhs.shape && lhs.data == rhs.data
  }
}

private struct Header: Decodable {
  struct Entry: Decodable {
    let dtype: String
    let shape: [Int]
    let data_offsets: [Int]
  }

  struct Key: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }
    init(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
  }

  var entries: [String: Entry] = [:]
  var metadata: [String: String] = [:]

  init(from decoder: Decoder) throws {
    let container = try decoder.container(keyedBy: Key.self)
    for key in container.allKeys {
      if key.stringValue == "__metadata__" {
        metadata = try container.decode([String: String].self, forKey: key)
      } else {
        entries[key.stringValue] = try container.decode(Entry.self, forKey: key)
      }
    }
  }
}

private struct ShardIndex: Decodable {
  let weight_map: [String: String]
}

/// The tensors of a safetensors file, or of the several files of a sharded model.
///
/// Files are memory mapped, so only the tensors that are converted are read.
public struct SafeTensors: Sendable {
  public static let indexName = "model.safetensors.index.json"

  public private(set) var tensors: [String: SafeTensor] = [:]
  /// The header's free text notes.
  public private(set) var metadata: [String: String] = [:]

  public var names: [String] { tensors.keys.sorted() }
  public subscript(_ name: String) -> SafeTensor? { tensors[name] }

  /// Reads a `.safetensors` file, a `.index.json` that lists shards, or a model directory.
  public init(contentsOf url: URL) throws {
    var url = url
    var isDirectory: ObjCBool = false
    if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
      isDirectory.boolValue
    {
      let index = url.appendingPathComponent(Self.indexName)
      url =
        FileManager.default.fileExists(atPath: index.path)
        ? index : url.appendingPathComponent("model.safetensors")
    }
    if url.lastPathComponent.hasSuffix(".index.json") {
      try readShards(url)
    } else {
      let file = try SafeTensors(data: Data(contentsOf: url, options: .alwaysMapped))
      (tensors, metadata) = (file.tensors, file.metadata)
    }
  }

  private mutating func readShards(_ url: URL) throws {
    let index: ShardIndex
    do { index = try JSONDecoder().decode(ShardIndex.self, from: Data(contentsOf: url)) } catch is
      DecodingError
    { throw SafeTensorsError.damaged("the shard index is not what was expected") }
    for (file, entries) in Dictionary(grouping: index.weight_map, by: \.value) {
      // Only a file beside the index: never a path that leads elsewhere.
      guard !file.isEmpty, !file.contains("/"), !file.hasPrefix(".") else {
        throw SafeTensorsError.damaged("the shard index names '\(file)'")
      }
      let shard = try SafeTensors(
        data: Data(
          contentsOf: url.deletingLastPathComponent().appendingPathComponent(file),
          options: .alwaysMapped))
      for (name, _) in entries {
        guard let tensor = shard[name] else { throw SafeTensorsError.missing([name]) }
        tensors[name] = tensor
      }
      metadata.merge(shard.metadata) { old, _ in old }
    }
  }

  /// Reads the bytes of one file.
  public init(data: Data) throws {
    guard data.count >= 8 else { throw SafeTensorsError.damaged("shorter than 8 bytes") }
    let length = data.prefix(8).reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
    guard length <= UInt64(maximumHeaderBytes), length <= UInt64(data.count - 8) else {
      throw SafeTensorsError.damaged("the header claims \(length) bytes")
    }
    let start = data.startIndex + 8
    let bufferStart = start + Int(length)
    let header: Header
    do {
      header = try JSONDecoder().decode(Header.self, from: data[start..<bufferStart])
    } catch {
      throw SafeTensorsError.damaged("the header is not the expected JSON")
    }
    let bufferSize = data.endIndex - bufferStart

    var places: [(begin: Int, end: Int)] = []
    for (name, entry) in header.entries {
      guard let dtype = SafeTensor.DType(rawValue: entry.dtype) else {
        throw SafeTensorsError.unsupportedType(entry.dtype)
      }
      let offsets = entry.data_offsets
      guard offsets.count == 2, offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= bufferSize,
        entry.shape.count <= 64, let count = checkedCount(entry.shape),
        count <= bufferSize, count * dtype.size == offsets[1] - offsets[0]
      else { throw SafeTensorsError.damaged("'\(name)' has an impossible shape or place") }
      var tensor = try SafeTensor(
        dtype: dtype, shape: entry.shape,
        data: data[bufferStart + offsets[0]..<bufferStart + offsets[1]])
      tensor.name = name
      tensors[name] = tensor
      places.append((offsets[0], offsets[1]))
    }
    // The tensors must fill the buffer exactly, without gaps or overlaps.
    var expected = 0
    for place in places.sorted(by: { ($0.begin, $0.end) < ($1.begin, $1.end) }) {
      guard place.begin == expected else {
        throw SafeTensorsError.damaged("tensors overlap or leave a gap")
      }
      expected = place.end
    }
    guard expected == bufferSize else {
      throw SafeTensorsError.damaged("the file is longer than its tensors")
    }
    metadata = header.metadata
  }

  /// Writes one file, replacing any at `url` only once it is complete.
  public static func write(
    _ tensors: [String: SafeTensor], to url: URL, metadata: [String: String] = [:]
  ) throws {
    // Widest types first keeps every tensor aligned to its element size.
    let order = tensors.keys.sorted {
      let (a, b) = (tensors[$0]!.dtype.size, tensors[$1]!.dtype.size)
      return a == b ? $0 < $1 : a > b
    }
    var header: [String: Any] = metadata.isEmpty ? [:] : ["__metadata__": metadata]
    var offset = 0
    for name in order {
      guard name != "__metadata__" else { throw SafeTensorsError.duplicateName(name) }
      let tensor = tensors[name]!
      header[name] = [
        "dtype": tensor.dtype.rawValue, "shape": tensor.shape,
        "data_offsets": [offset, offset + tensor.data.count],
      ]
      offset += tensor.data.count
    }
    var json = try JSONSerialization.data(
      withJSONObject: header, options: [.sortedKeys, .withoutEscapingSlashes])
    json.append(contentsOf: repeatElement(UInt8(ascii: " "), count: (8 - json.count % 8) % 8))
    guard json.count <= maximumHeaderBytes else {
      throw SafeTensorsError.damaged("the header would be over 100 MB")
    }

    let temporary = url.deletingLastPathComponent()
      .appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: temporary) }
    try withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) }.write(to: temporary)
    let file = try FileHandle(forWritingTo: temporary)
    defer { try? file.close() }
    try file.seekToEnd()
    try file.write(contentsOf: json)
    for name in order { try file.write(contentsOf: tensors[name]!.data) }
    try file.close()
    guard rename(temporary.path, url.path) == 0 else {
      throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path])
    }
  }

  /// Writes a model directory in Hugging Face's layout: files of about `shardBytes` each and an
  /// index, or a single `model.safetensors` if everything fits in one.
  public static func write(
    _ tensors: [String: SafeTensor], toDirectory directory: URL, shardBytes: Int,
    metadata: [String: String] = [:]
  ) throws {
    precondition(shardBytes > 0, "shards need a positive size")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    var shards: [[String: SafeTensor]] = [[:]]
    var size = 0
    for name in tensors.keys.sorted() {
      let tensor = tensors[name]!
      if size + tensor.data.count > shardBytes && !shards[shards.count - 1].isEmpty {
        shards.append([:])
        size = 0
      }
      shards[shards.count - 1][name] = tensor
      size += tensor.data.count
    }
    let index = directory.appendingPathComponent(indexName)
    // A leftover index would take precedence over what is written now.
    if FileManager.default.fileExists(atPath: index.path) {
      try FileManager.default.removeItem(at: index)
    }
    if shards.count == 1 {
      let url = directory.appendingPathComponent("model.safetensors")
      try write(shards[0], to: url, metadata: metadata)
      return
    }
    var map: [String: String] = [:]
    for (number, shard) in shards.enumerated() {
      let file = String(format: "model-%05d-of-%05d.safetensors", number + 1, shards.count)
      try write(shard, to: directory.appendingPathComponent(file), metadata: metadata)
      for name in shard.keys { map[name] = file }
    }
    let total = tensors.values.reduce(0) { $0 + $1.data.count }
    try JSONSerialization.data(
      withJSONObject: ["metadata": ["total_size": total], "weight_map": map],
      options: [.prettyPrinted, .sortedKeys]
    ).write(to: index, options: .atomic)
  }
}

private func widen(_ bits: [UInt16]) -> [Float] {
  bits.map { Float(bitPattern: UInt32($0) << 16) }
}

private func narrow(_ bits: [UInt16]) -> [Float16] {
  bits.map { Float16(Float(bitPattern: UInt32($0) << 16)) }
}
