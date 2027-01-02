import Foundation

// Reading GGUF, the single file that llama.cpp and Ollama keep a model in: settings, a table of
// tensors, then their bytes. The file is untrusted, so every count and offset is checked.

public enum GGUFError: Error, CustomStringConvertible, Equatable {
  case damaged(String)
  case unsupported(String)
  case missing(String)
  case ollama(String)

  public var description: String {
    switch self {
    case .damaged(let why): return "damaged GGUF file: \(why)"
    case .unsupported(let what): return "\(what) is not supported"
    case .missing(let what): return "the GGUF file has no \(what)"
    case .ollama(let why): return "Ollama has no \(why)"
    }
  }
}

public struct GGUFFile: Sendable {
  public enum Value: Sendable, Equatable {
    case integer(Int64)
    case number(Double)
    case flag(Bool)
    case text(String)
    case list([Value])

    public var integer: Int64? { if case .integer(let v) = self { v } else { nil } }
    public var number: Double? {
      switch self {
      case .number(let v): v
      case .integer(let v): Double(v)
      default: nil
      }
    }
    public var flag: Bool? { if case .flag(let v) = self { v } else { nil } }
    public var text: String? { if case .text(let v) = self { v } else { nil } }
    public var list: [Value]? { if case .list(let v) = self { v } else { nil } }
  }

  public struct Tensor: Sendable {
    public let name: String
    /// Slowest dimension first, as elsewhere in Nabla; the file lists them the other way round.
    public let shape: [Int]
    /// ggml's number for the element type.
    public let type: UInt32
    public let data: Data
    public var typeName: String { GGUFFile.typeNames[type] ?? "type \(type)" }
  }

  static let typeNames: [UInt32: String] = [
    0: "F32", 1: "F16", 2: "Q4_0", 6: "Q5_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K", 30: "BF16",
  ]
  /// Elements and bytes in one block of each type.
  static let blocks: [UInt32: (elements: Int, bytes: Int)] = [
    0: (1, 4), 1: (1, 2), 2: (32, 18), 6: (32, 22), 8: (32, 34), 12: (256, 144), 14: (256, 210), 30: (1, 2),
  ]

  public let metadata: [String: Value]
  public let tensors: [String: Tensor]

  public subscript(_ name: String) -> Tensor? { tensors[name] }

  /// The file is mapped, so its tensors are read as they are used.
  public init(contentsOf url: URL) throws {
    try self.init(data: Data(contentsOf: url, options: .alwaysMapped))
  }

  public init(data: Data) throws {
    var reader = Reader(data: data)
    guard try reader.bytes(4).elementsEqual("GGUF".utf8) else {
      throw GGUFError.damaged("it does not start with GGUF")
    }
    let version = try reader.uint32()
    guard version == 2 || version == 3 else { throw GGUFError.unsupported("GGUF version \(version)") }
    let tensorCount = try reader.uint64()
    let valueCount = try reader.uint64()
    guard tensorCount <= 100_000, valueCount <= 100_000 else {
      throw GGUFError.damaged("it lists too many entries")
    }

    var metadata: [String: Value] = [:]
    for _ in 0..<valueCount {
      let key = try reader.string()
      metadata[key] = try reader.value(try reader.uint32(), depth: 0)
    }

    var table: [(name: String, shape: [Int], type: UInt32, offset: UInt64, size: Int)] = []
    for _ in 0..<tensorCount {
      let name = try reader.string()
      let rank = try reader.uint32()
      guard rank >= 1 && rank <= 4 else { throw GGUFError.damaged("\(name) has \(rank) dimensions") }
      var shape: [Int] = []
      var count = 1
      for _ in 0..<rank {
        let size = try reader.uint64()
        guard size > 0, size <= 1 << 32, count <= (1 << 40) / Int(size) else {
          throw GGUFError.damaged("\(name) has an impossible size")
        }
        count *= Int(size)
        shape.append(Int(size))
      }
      let type = try reader.uint32()
      let offset = try reader.uint64()
      // A type we cannot read is kept, with no data, so that the file can still be looked at.
      var size = 0
      if let block = Self.blocks[type] {
        guard shape[0] % block.elements == 0 else {
          throw GGUFError.damaged("\(name) does not divide into blocks")
        }
        size = count / block.elements * block.bytes
      }
      // llama.cpp may write four dimensions, the unused ones being 1.
      while shape.count > 1 && shape.last == 1 { shape.removeLast() }
      table.append((name, shape.reversed(), type, offset, size))
    }

    let alignment = metadata["general.alignment"]?.integer ?? 32
    guard alignment > 0, alignment <= 1 << 16, alignment & (alignment - 1) == 0 else {
      throw GGUFError.damaged("the alignment is not a power of two")
    }
    let a = Int(alignment)
    let start = (reader.position + a - 1) / a * a
    var tensors: [String: Tensor] = [:]
    for entry in table {
      guard start <= data.count, entry.offset <= UInt64(data.count - start),
        entry.size <= data.count - start - Int(entry.offset),
        entry.offset % UInt64(a) == 0
      else { throw GGUFError.damaged("\(entry.name) lies outside the file") }
      let from = data.startIndex + start + Int(entry.offset)
      guard
        tensors.updateValue(
          Tensor(
            name: entry.name, shape: entry.shape, type: entry.type,
            data: data[from..<from + entry.size]),
          forKey: entry.name) == nil
      else { throw GGUFError.damaged("\(entry.name) appears twice") }
    }
    self.metadata = metadata
    self.tensors = tensors
  }

  private struct Reader {
    let data: Data
    var position = 0

    mutating func bytes(_ count: Int) throws -> Data {
      guard count >= 0, count <= data.count - position else {
        throw GGUFError.damaged("it ends too early")
      }
      let from = data.startIndex + position
      position += count
      return data[from..<from + count]
    }

    mutating func unsigned(_ size: Int) throws -> UInt64 {
      try bytes(size).reversed().reduce(0) { $0 << 8 | UInt64($1) }
    }
    mutating func uint32() throws -> UInt32 { UInt32(try unsigned(4)) }
    mutating func uint64() throws -> UInt64 { try unsigned(8) }

    mutating func string() throws -> String {
      let length = try uint64()
      guard length <= UInt64(data.count - position) else {
        throw GGUFError.damaged("a text is longer than the file")
      }
      return String(decoding: try bytes(Int(length)), as: UTF8.self)
    }

    mutating func value(_ type: UInt32, depth: Int) throws -> Value {
      switch type {
      case 0: return .integer(Int64(try unsigned(1)))
      case 1: return .integer(Int64(Int8(truncatingIfNeeded: try unsigned(1))))
      case 2: return .integer(Int64(try unsigned(2)))
      case 3: return .integer(Int64(Int16(truncatingIfNeeded: try unsigned(2))))
      case 4: return .integer(Int64(try unsigned(4)))
      case 5: return .integer(Int64(Int32(truncatingIfNeeded: try unsigned(4))))
      case 6: return .number(Double(Float(bitPattern: try uint32())))
      case 7: return .flag(try unsigned(1) != 0)
      case 8: return .text(try string())
      case 9:
        guard depth < 4 else { throw GGUFError.damaged("lists are nested too deeply") }
        let element = try uint32()
        let count = try uint64()
        // Every element takes at least a byte.
        guard count <= UInt64(data.count - position) else {
          throw GGUFError.damaged("a list is longer than the file")
        }
        var list: [Value] = []
        list.reserveCapacity(Int(count))
        for _ in 0..<count { list.append(try value(element, depth: depth + 1)) }
        return .list(list)
      case 10, 11:
        return .integer(Int64(bitPattern: try uint64()))
      case 12: return .number(Double(bitPattern: try uint64()))
      default: throw GGUFError.damaged("a value of unknown type \(type)")
      }
    }
  }
}

/// A model that Ollama has already downloaded. Its folder is only read.
public enum Ollama {
  /// The GGUF file of `name`, such as "llama3.2" or "llama3.2:1b".
  public static func modelFile(
    _ name: String,
    models: URL = FileManager.default.homeDirectoryForCurrentUser
      .appendingPathComponent(".ollama/models")
  ) throws -> URL {
    let halves = name.split(separator: ":", omittingEmptySubsequences: false).map(String.init)
    var parts = halves[0].split(separator: "/", omittingEmptySubsequences: false).map(String.init)
    let tag = halves.count > 1 ? halves[1] : "latest"
    if parts.count == 1 { parts.insert("library", at: 0) }
    if parts.count == 2 { parts.insert("registry.ollama.ai", at: 0) }
    guard halves.count <= 2, parts.count == 3,
      (parts + [tag]).allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." })
    else { throw GGUFError.ollama("model called \(name)") }
    let manifest = (parts + [tag]).reduce(models.appendingPathComponent("manifests")) {
      $0.appendingPathComponent($1)
    }
    struct Manifest: Decodable {
      struct Layer: Decodable {
        let mediaType: String
        let digest: String
      }
      let layers: [Layer]
    }
    guard let data = try? Data(contentsOf: manifest),
      let layers = try? JSONDecoder().decode(Manifest.self, from: data).layers,
      let digest = layers.first(where: { $0.mediaType == "application/vnd.ollama.image.model" })?.digest,
      digest.hasPrefix("sha256:"), digest.dropFirst(7).allSatisfy(\.isHexDigit)
    else { throw GGUFError.ollama("model called \(name)") }
    let file = models.appendingPathComponent("blobs/sha256-\(digest.dropFirst(7))")
    guard FileManager.default.fileExists(atPath: file.path) else {
      throw GGUFError.ollama("weights for \(name) here (run: ollama pull \(name))")
    }
    return file
  }
}
