import Foundation
import Nabla
import Testing

@Model struct Named {
  var layers: [Dense]
  var norm: BatchNorm
  var head: Dense
}

private func makeModel(seed: UInt64) -> Named {
  var generator = SeededGenerator(seed: seed)
  return Named(
    layers: [
      Dense(inputs: 3, outputs: 4, using: &generator),
      Dense(inputs: 4, outputs: 4, using: &generator),
    ],
    norm: BatchNorm(channels: 4),
    head: Dense(inputs: 4, outputs: 2, using: &generator))
}

/// A file made by hand, to get things wrong on purpose.
private func file(_ header: String, _ body: [UInt8] = [], length: UInt64? = nil) -> Data {
  var data = withUnsafeBytes(of: (length ?? UInt64(header.utf8.count)).littleEndian) { Data($0) }
  data.append(contentsOf: header.utf8)
  data.append(contentsOf: body)
  return data
}

private func entry(_ dtype: String, _ shape: String, _ begin: Int, _ end: Int) -> String {
  "{\"dtype\":\"\(dtype)\",\"shape\":\(shape),\"data_offsets\":[\(begin),\(end)]}"
}

private func temporaryDirectory() throws -> URL {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(
    "nabla-safetensors-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
  return url
}

@Suite struct SafeTensorsTests {
  @Test func everyTypeRoundTrips() throws {
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = directory.appendingPathComponent("a.safetensors")
    let floats: [Float] = [0, -0.0, 1.5, .infinity, -.infinity, 1e-40]
    let stored: [String: SafeTensor] = [
      "f32": SafeTensor(Tensor<Float>(shape: [2, 3], values: floats)),
      "f16": SafeTensor(Tensor<Float16>(shape: [2], values: [1.25, -2])),
      "f64": SafeTensor(Tensor<Double>(shape: [1], values: [.pi])),
      "i32": SafeTensor(Tensor<Int32>(shape: [2], values: [.min, .max])),
      "bool": SafeTensor(Tensor<Bool>(shape: [3], values: [true, false, true])),
      "scalar": SafeTensor(Tensor<Float>(7)),
      "empty": SafeTensor(Tensor<Float>(shape: [0, 5], values: [])),
      "odd name / \"quoted\" é": SafeTensor(Tensor<Float>(shape: [1], values: [3])),
    ]
    try SafeTensors.write(stored, to: url, metadata: ["note": "round trip"])
    let read = try SafeTensors(contentsOf: url)
    #expect(read.tensors == stored)
    #expect(read.metadata == ["note": "round trip"])
    let back: Tensor<Float> = try read["f32"]!.tensor()
    #expect(back.shape == [2, 3] && back.values.map(\.bitPattern) == floats.map(\.bitPattern))
    #expect(try read["f16"]!.tensor(of: Float16.self).values == [1.25, -2])
    #expect(try read["f16"]!.tensor().values == [1.25, -2])
    #expect(try read["f64"]!.tensor(of: Double.self).values == [.pi])
    #expect(try read["i32"]!.integers().values == [.min, .max])
    #expect(try read["bool"]!.booleans().values == [true, false, true])
    #expect(try read["scalar"]!.tensor().shape == [])
    #expect(try read["empty"]!.tensor().shape == [0, 5])
    #expect(throws: SafeTensorsError.self) { try read["i32"]!.tensor() }
    #expect(throws: SafeTensorsError.self) { try read["f32"]!.integers() }
    #expect(throws: SafeTensorsError.self) { try read["f32"]!.booleans() }
    // Writing over an existing file, and no temporary files left behind.
    try SafeTensors.write([:], to: url)
    #expect(try SafeTensors(contentsOf: url).names == [])
    #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path) == ["a.safetensors"])
  }

  @Test func bfloat16AndWideIntegers() throws {
    // 1, -2, 0.5 and 3.140625 as BF16, then two I64s.
    let body: [UInt8] =
      [0x80, 0x3F, 0x00, 0xC0, 0x00, 0x3F, 0x49, 0x40]
      + [5, 0, 0, 0, 0, 0, 0, 0] + [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]
    let header =
      "{\"a\":\(entry("BF16", "[4]", 0, 8)),\"b\":\(entry("I64", "[1]", 8, 16)),"
      + "\"c\":\(entry("I64", "[1]", 16, 24))}"
    let read = try SafeTensors(data: file(header, body))
    #expect(try read["a"]!.tensor().values == [1, -2, 0.5, 3.140625])
    #expect(try read["a"]!.tensor(of: Float16.self).values == [1, -2, 0.5, 3.140625])
    #expect(try read["b"]!.integers().values == [5])
    #expect(throws: SafeTensorsError.self) { try read["c"]!.integers() }
  }

  /// A file slice does not start at index 0.
  @Test func readsASliceOfData() throws {
    let whole = Data([9, 9, 9]) + file("{\"a\":\(entry("U8", "[2]", 0, 2))}", [4, 5])
    #expect(try SafeTensors(data: whole.dropFirst(3))["a"]!.integers().values == [4, 5])
  }

  @Test func rejectsDamagedFiles() {
    let good = entry("F32", "[1]", 0, 4)
    let four: [UInt8] = [0, 0, 0, 0]
    let bad: [(String, Data)] = [
      ("empty", Data()),
      ("short", Data([1, 2, 3])),
      ("huge header", file("{}", length: .max)),
      ("header past the end", file("{}", length: 3)),
      ("not JSON", file("{nonsense")),
      ("an array", file("[]")),
      ("unknown type", file("{\"a\":\(entry("C64", "[1]", 0, 8))}", four + four)),
      ("truncated", file("{\"a\":\(good)}", [0, 0])),
      ("trailing bytes", file("{\"a\":\(good)}", four + [0])),
      ("overlap", file("{\"a\":\(good),\"b\":\(good)}", four)),
      ("gap", file("{\"a\":\(entry("F32", "[1]", 4, 8))}", four + four)),
      ("reversed", file("{\"a\":\(entry("F32", "[1]", 4, 0))}", four)),
      ("negative offset", file("{\"a\":\(entry("F32", "[1]", -4, 0))}", four)),
      ("negative size", file("{\"a\":\(entry("F32", "[-1,-1]", 0, 4))}", four)),
      ("overflow", file("{\"a\":\(entry("F32", "[4611686018427387904,4]", 0, 4))}", four)),
      ("large size", file("{\"a\":\(entry("F64", "[9223372036854775807]", 0, 4))}", four)),
      ("fraction", file("{\"a\":\(entry("F32", "[1.5]", 0, 4))}", four)),
      ("wrong length", file("{\"a\":\(entry("F32", "[2]", 0, 4))}", four)),
      ("one offset", file("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}", four)),
    ]
    for (name, data) in bad {
      #expect(throws: SafeTensorsError.self, "\(name)") { try SafeTensors(data: data) }
    }
  }

  /// Damage at random places gives a result or an error, never a crash.
  @Test func survivesRandomDamage() throws {
    let header =
      "{\"a\":\(entry("F32", "[2,2]", 0, 16)),\"b\":\(entry("I64", "[1]", 16, 24))}"
    let good = file(header, [UInt8](repeating: 1, count: 24))
    var generator = SeededGenerator(seed: 4)
    let replacements: [UInt8] = Array("0123456789-[]{},:\"eE. ".utf8) + [0, 255]
    var rejected = 0
    for _ in 0..<20_000 {
      var data = good
      for _ in 0..<Int.random(in: 1...3, using: &generator) {
        data[Int.random(in: 0..<data.count, using: &generator)] =
          replacements.randomElement(using: &generator)!
      }
      if Bool.random(using: &generator) {
        data = data.prefix(Int.random(in: 0...data.count, using: &generator))
      }
      do {
        let read = try SafeTensors(data: data)
        for tensor in read.tensors.values {
          _ = try? tensor.tensor()
          _ = try? tensor.integers()
        }
      } catch is SafeTensorsError {
        rejected += 1
      }
    }
    #expect(rejected > 10_000)
  }

  @Test func modelsSaveByName() throws {
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = directory.appendingPathComponent("model.safetensors")
    var saved = makeModel(seed: 1)
    saved.norm.statistics.mean = Tensor(shape: [4], values: [1, 2, 3, 4])
    #expect(
      saved.namedTensors.map(\.name) == [
        "layers.0.weight", "layers.0.bias", "layers.1.weight", "layers.1.bias", "norm.scale",
        "norm.offset", "head.weight", "head.bias", "norm.running_mean", "norm.running_var",
      ])
    try saved.saveSafeTensors(to: url)
    var loaded = makeModel(seed: 2)
    try loaded.loadSafeTensors(from: url)
    #expect(loaded.namedTensors.map(\.tensor) == saved.namedTensors.map(\.tensor))
    // The directory form.
    var again = makeModel(seed: 3)
    try again.loadSafeTensors(from: directory)
    #expect(again.namedTensors.map(\.tensor) == saved.namedTensors.map(\.tensor))
  }

  @Test func modelsRenameAndRefuseMismatches() throws {
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = directory.appendingPathComponent("model.safetensors")
    let saved = makeModel(seed: 1)
    let prefixed = { (name: String) in "model." + name }
    try saved.saveSafeTensors(to: url, renaming: prefixed)
    var model = makeModel(seed: 2)
    let before = model.namedTensors.map(\.tensor)
    #expect(throws: SafeTensorsError.self) { try model.loadSafeTensors(from: url) }
    var stored = try SafeTensors(contentsOf: url).tensors
    stored["model.head.bias"] = SafeTensor(Tensor<Float>.zeros([3]))
    try SafeTensors.write(stored, to: url)
    #expect(
      throws: SafeTensorsError.wrongShape(name: "model.head.bias", file: [3], model: [2])
    ) { try model.loadSafeTensors(from: url, renaming: prefixed) }
    stored["model.head.bias"] = SafeTensor(Tensor<Float>.zeros([2]))
    stored["extra"] = SafeTensor(Tensor<Float>.zeros([1]))
    try SafeTensors.write(stored, to: url)
    #expect(throws: SafeTensorsError.unused(["extra"])) {
      try model.loadSafeTensors(from: url, renaming: prefixed)
    }
    #expect(throws: SafeTensorsError.duplicateName("same")) {
      try model.loadSafeTensors(from: url) { _ in "same" }
    }
    // Nothing above changed the model.
    #expect(model.namedTensors.map(\.tensor) == before)
    try model.loadSafeTensors(from: url, allowingUnused: true, renaming: prefixed)
    #expect(model.head.bias.values == [0, 0])
    #expect(model.head.weight == saved.head.weight)
    #expect(throws: SafeTensorsError.duplicateName("same")) {
      try saved.safeTensors { _ in "same" }
    }
  }

  @Test func shardedModels() throws {
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let saved = makeModel(seed: 1)
    try SafeTensors.write(saved.safeTensors(), toDirectory: directory, shardBytes: 64)
    let files = try FileManager.default.contentsOfDirectory(atPath: directory.path)
    #expect(files.count > 3 && files.contains(SafeTensors.indexName))
    var loaded = makeModel(seed: 2)
    try loaded.loadSafeTensors(from: directory)
    #expect(loaded.namedTensors.map(\.tensor) == saved.namedTensors.map(\.tensor))
    // One large shard replaces the index, so the old shards are not read.
    try SafeTensors.write(loaded.safeTensors(), toDirectory: directory, shardBytes: 1 << 20)
    #expect(
      !FileManager.default.fileExists(
        atPath: directory.appendingPathComponent(SafeTensors.indexName).path))
    try loaded.loadSafeTensors(from: directory)
  }

  @Test func shardIndexCannotLeaveItsFolder() throws {
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let index = directory.appendingPathComponent(SafeTensors.indexName)
    for name in ["../outside.safetensors", "/etc/hosts", "..", ""] {
      try Data("{\"weight_map\":{\"a\":\"\(name)\"}}".utf8).write(to: index)
      #expect(throws: SafeTensorsError.self) { try SafeTensors(contentsOf: directory) }
    }
    try Data("{}".utf8).write(to: index)
    #expect(throws: SafeTensorsError.self) { try SafeTensors(contentsOf: directory) }
  }
}
