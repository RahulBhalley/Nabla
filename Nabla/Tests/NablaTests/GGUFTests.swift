import Foundation
import Nabla
import Testing

/// Writes a GGUF file, as llama.cpp lays one out.
private struct Writer {
  var metadata: [(String, Any)] = []
  /// Shapes slowest first.
  var tensors: [(name: String, shape: [Int], type: UInt32, data: Data)] = []

  var data: Data {
    var out = Data("GGUF".utf8)
    func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
    func string(_ s: String) {
      put(UInt64(s.utf8.count))
      out.append(contentsOf: s.utf8)
    }
    func type(_ value: Any) -> UInt32 {
      switch value {
      case is UInt32: 4
      case is Float: 6
      case is Bool: 7
      case is String: 8
      default: 9
      }
    }
    func value(_ v: Any) {
      switch v {
      case let v as UInt32: put(v)
      case let v as Float: put(v.bitPattern)
      case let v as Bool: put(UInt8(v ? 1 : 0))
      case let v as String: string(v)
      case let v as [String]:
        put(UInt32(8)); put(UInt64(v.count)); v.forEach(string)
      case let v as [UInt32]:
        put(UInt32(4)); put(UInt64(v.count)); v.forEach { put($0) }
      default: fatalError()
      }
    }
    put(UInt32(3))
    put(UInt64(tensors.count))
    put(UInt64(metadata.count))
    for (key, v) in metadata {
      string(key)
      put(type(v))
      value(v)
    }
    var offset = 0
    for t in tensors {
      string(t.name)
      put(UInt32(t.shape.count))
      t.shape.reversed().forEach { put(UInt64($0)) }
      put(t.type)
      put(UInt64(offset))
      offset += (t.data.count + 31) / 32 * 32
    }
    out.append(Data(count: (32 - out.count % 32) % 32))
    for t in tensors {
      out.append(t.data)
      out.append(Data(count: (32 - t.data.count % 32) % 32))
    }
    return out
  }
}

private func bytes<T>(_ values: [T]) -> Data { values.withUnsafeBytes { Data($0) } }

/// Random blocks of a format, with scales that are ordinary numbers.
private func randomWeight(
  _ format: QuantizedWeight.Format, outputs: Int, inputs: Int, seed: UInt64
) -> Data {
  var generator = SeededGenerator(seed: seed)
  let (elements, size): (Int, Int) =
    switch format {
    case .q4_0: (32, 18)
    case .q5_0: (32, 22)
    case .q8_0: (32, 34)
    case .q4_K: (256, 144)
    case .q6_K: (256, 210)
    case .f32: (32, 128)
    case .f16, .bf16: (32, 64)
    }
  let blocks = outputs * inputs / elements
  var data = [UInt8]((0..<blocks * size).map { _ in UInt8.random(in: 0...255, using: &generator) })
  func put(_ value: Float16, _ at: Int) {
    data[at] = UInt8(value.bitPattern & 255)
    data[at + 1] = UInt8(value.bitPattern >> 8)
  }
  for b in 0..<blocks {
    let at = b * size
    let scale = Float16.random(in: 0.001...0.02, using: &generator)
    switch format {
    case .q4_0, .q5_0, .q8_0: put(scale, at)
    case .q4_K:
      put(scale / 8, at)
      put(scale / 8, at + 2)
    case .q6_K: put(scale / 64, at + 208)
    case .f16: for j in 0..<32 { put(.random(in: -1...1, using: &generator), at + 2 * j) }
    case .f32, .bf16:
      let floats = (0..<32).map { _ in Float.random(in: -1...1, using: &generator) }
      let raw = format == .f32 ? bytes(floats) : bytes(floats.map { UInt16($0.bitPattern >> 16) })
      data.replaceSubrange(at..<at + size, with: raw)
    }
  }
  return Data(data)
}

/// The tiny model of `tinyFolder` as a GGUF file, in `F32`, `F16` or a mixture.
private func tinyGGUF(_ change: (inout Writer) -> Void = { _ in }) throws -> (Writer, URL) {
  let folder = try tinyFolder(
    config: {
      $0["vocab_size"] = 96
      $0["hidden_size"] = 64
      $0["intermediate_size"] = 96
      $0["max_position_embeddings"] = 64
      $0["num_attention_heads"] = 4
      $0["num_key_value_heads"] = 2
    },
    weights: { weights in
      var generator = SeededGenerator(seed: 2)
      func random(_ shape: [Int]) -> Tensor<Float> {
        .randomNormal(shape, standardDeviation: 0.3, using: &generator)
      }
      for (name, t) in weights {
        var shape = t.shape.map { [8: 64, 12: 96, 11: 96, 4: 32][$0]! }
        if name == "model.embed_tokens.weight" { shape = [96, 64] }
        weights[name] = random(shape)
      }
    })
  let file = try SafeTensors(contentsOf: folder)
  var writer = Writer()
  let words = (0..<96).map { String(UnicodeScalar(UInt8(33 + $0 % 94))) + String(repeating: "x", count: $0 / 94) }
  writer.metadata = [
    ("general.architecture", "llama"), ("llama.embedding_length", UInt32(64)),
    ("llama.feed_forward_length", UInt32(96)), ("llama.block_count", UInt32(2)),
    ("llama.attention.head_count", UInt32(4)), ("llama.attention.head_count_kv", UInt32(2)),
    ("llama.context_length", UInt32(64)), ("llama.attention.layer_norm_rms_epsilon", Float(1e-6)),
    ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.tokens", words),
    ("tokenizer.ggml.merges", [String]()),
  ]
  func add(_ from: String, _ to: String, heads: Int? = nil) throws {
    let tensor = try #require(file[from])
    var values = try tensor.tensor().values
    if let heads {
      // As llama.cpp's converter reorders query and key rows.
      let (rows, columns) = (tensor.shape[0], tensor.shape[1])
      let size = rows / heads
      let published = values
      for head in 0..<heads {
        for j in 0..<size / 2 {
          for p in 0..<2 {
            let to = head * size + 2 * j + p, from = head * size + p * size / 2 + j
            values.replaceSubrange(
              to * columns..<(to + 1) * columns,
              with: published[from * columns..<(from + 1) * columns])
          }
        }
      }
    }
    writer.tensors.append((to, tensor.shape, 0, bytes(values)))
  }
  try add("model.embed_tokens.weight", "token_embd.weight")
  try add("model.norm.weight", "output_norm.weight")
  for layer in 0..<2 {
    let (p, q) = ("model.layers.\(layer).", "blk.\(layer).")
    try add(p + "input_layernorm.weight", q + "attn_norm.weight")
    try add(p + "post_attention_layernorm.weight", q + "ffn_norm.weight")
    try add(p + "self_attn.q_proj.weight", q + "attn_q.weight", heads: 4)
    try add(p + "self_attn.k_proj.weight", q + "attn_k.weight", heads: 2)
    try add(p + "self_attn.v_proj.weight", q + "attn_v.weight")
    try add(p + "self_attn.o_proj.weight", q + "attn_output.weight")
    try add(p + "mlp.gate_proj.weight", q + "ffn_gate.weight")
    try add(p + "mlp.up_proj.weight", q + "ffn_up.weight")
    try add(p + "mlp.down_proj.weight", q + "ffn_down.weight")
  }
  change(&writer)
  return (writer, folder)
}

@Suite struct GGUFTests {
  /// Each format, on the GPU and the CPU, gives what multiplying by its numbers gives.
  @Test(arguments: QuantizedWeight.Format.allCases)
  func quantizedProducts(_ format: QuantizedWeight.Format) throws {
    let (outputs, inputs) = (67, 512)
    let weight = try QuantizedWeight(
      format: format, outputs: outputs, inputs: inputs,
      data: randomWeight(format, outputs: outputs, inputs: inputs, seed: UInt64(format.rawValue) + 1))
    let dense = Tensor<Float>(shape: [outputs, inputs], values: weight.rows(Array(0..<outputs)))
    let finite = dense.values.allSatisfy { $0.isFinite }
    #expect(finite)
    var generator = SeededGenerator(seed: 3)
    for rows in [1, 8, 9, 20] {
      let x = Tensor<Float>.randomNormal([rows, inputs], using: &generator)
      let expected = Compute.$device.withValue(.cpu) { matmul(x, dense.transposed()).values }
      for device in [Device.cpu, .automatic] {
        let found = Compute.$device.withValue(device) { weight.multiply(x) }
        #expect(found.shape == [rows, outputs])
        let worst = zip(found.values, expected).reduce(0) { max($0, abs($1.0 - $1.1)) }
        let scale = expected.reduce(0) { max($0, abs($1)) }
        #expect(worst <= 1e-5 * max(scale, 1), "\(format) \(device) \(rows) rows: \(worst) of \(scale)")
      }
    }
  }

  /// Enough outputs for the other GPU kernel.
  @Test(arguments: QuantizedWeight.Format.allCases)
  func wideQuantizedProducts(_ format: QuantizedWeight.Format) throws {
    let (outputs, inputs) = (9001, 256)
    let weight = try QuantizedWeight(
      format: format, outputs: outputs, inputs: inputs,
      data: randomWeight(format, outputs: outputs, inputs: inputs, seed: 11))
    var generator = SeededGenerator(seed: 4)
    let x = Tensor<Float>.randomNormal([2, inputs], using: &generator)
    let expected = Compute.$device.withValue(.cpu) { weight.multiply(x).values }
    let found = weight.multiply(x).values
    let scale = expected.reduce(0) { max($0, abs($1)) }
    #expect(zip(found, expected).allSatisfy { abs($0 - $1) <= 1e-5 * max(scale, 1) })
  }

  /// Repeating leading, middle and trailing axes on the CPU, where whole blocks are copied.
  @Test func broadcastsInBlocks() {
    let cases: [([Int], [Int])] = [
      ([2, 1, 3, 4], [2, 3, 3, 4]), ([3, 4], [2, 3, 4]), ([2, 3, 1], [2, 3, 4]),
      ([1], [2, 3]), ([], [2, 2]), ([2, 1], [2, 0]), ([0, 1, 4], [0, 3, 4]), ([1, 2], [3, 2]),
    ]
    Compute.$device.withValue(.cpu) {
      for (from, to) in cases {
        let count = from.reduce(1, *)
        let x = Tensor<Float>(shape: from, values: (0..<count).map { Float($0) })
        let found = x.expanded(to: to).values
        var expected: [Float] = []
        for i in 0..<to.reduce(1, *) {
          var (rest, source, stride) = (i, 0, 1)
          for axis in (0..<to.count).reversed() {
            let index = rest % to[axis]
            rest /= to[axis]
            let own = axis - (to.count - from.count)
            if own >= 0 && from[own] != 1 {
              source += index * stride
              stride *= from[own]
            }
          }
          expected.append(Float(source))
        }
        #expect(found == expected, "\(from) to \(to)")
      }
    }
  }

  /// A few numbers worked out by hand from the block layouts.
  @Test func decodesBlocks() throws {
    var q4 = Data([0x00, 0x3C])  // A scale of 1.
    q4.append(contentsOf: (0..<16).map { UInt8($0) | UInt8(15 - $0) << 4 })
    let four = try QuantizedWeight(format: .q4_0, outputs: 1, inputs: 32, data: q4)
    let low = (0..<16).map { Float($0 - 8) }
    let high = (0..<16).map { Float(7 - $0) }
    let found = four.rows([0])
    #expect(found == low + high)
    var q8 = Data([0x00, 0x40])  // A scale of 2.
    q8.append(contentsOf: (0..<32).map { UInt8(bitPattern: Int8($0 - 16)) })
    let eight = try QuantizedWeight(format: .q8_0, outputs: 1, inputs: 32, data: q8)
    let doubled: [Float] = (0..<32).map { Float(2 * ($0 - 16)) }
    let read = eight.rows([0])
    #expect(read == doubled)
    #expect(throws: GGUFError.self) { try QuantizedWeight(format: .q8_0, outputs: 1, inputs: 33, data: q8) }
    #expect(throws: GGUFError.self) { try QuantizedWeight(format: .q8_0, outputs: 2, inputs: 32, data: q8) }
  }

  @Test func matchesTheSameModelInSafetensors() throws {
    let (writer, folder) = try tinyGGUF()
    defer { try? FileManager.default.removeItem(at: folder) }
    let dense = try CausalLanguageModel<Float>(directory: folder)
    let packed = try GGUFLanguageModel(GGUFFile(data: writer.data))
    #expect(packed.configuration.layers == 2 && packed.configuration.tiedEmbeddings)
    let ids: [Int32] = [1, 5, 9, 2, 60, 33, 7, 7, 40, 95]
    for device in [Device.cpu, .automatic] {
      try Compute.$device.withValue(device) {
        var a = dense.newCaches(), b = packed.newCaches()
        for part in [ids[0..<6], ids[6..<7], ids[7..<10]] {
          let x = try dense.logits(Array(part), caches: &a).values
          let y = try packed.logits(Array(part), caches: &b).values
          #expect(zip(x, y).allSatisfy { abs($0 - $1) < 1e-3 })
        }
        let first = try dense.generate(tokens: [3, 4], maxTokens: 12)
        let second = try packed.generate(tokens: [3, 4], maxTokens: 12)
        #expect(first == second)
      }
    }
    #expect(packed.tokenizer?.encode("abc") == [64, 65, 66])
  }

  @Test func refusesWhatItCannotRun() throws {
    let changes: [(inout Writer) -> Void] = [
      { $0.metadata[0].1 = "gemma3" },
      { $0.metadata.removeAll { $0.0 == "llama.block_count" } },
      { $0.metadata.removeAll { $0.0 == "tokenizer.ggml.tokens" } },
      { $0.metadata.append(("llama.rope.dimension_count", UInt32(8))) },
      { $0.metadata.append(("tokenizer.ggml.pre", "llama3")) },
      { $0.metadata.append(("tokenizer.ggml.add_bos_token", true)) },
      { $0.tensors.removeAll { $0.name == "blk.1.ffn_up.weight" } },
      { $0.tensors[3].shape = [32, 128] },
    ]
    for change in changes {
      let (writer, folder) = try tinyGGUF(change)
      defer { try? FileManager.default.removeItem(at: folder) }
      #expect(throws: (any Error).self) { try GGUFLanguageModel(GGUFFile(data: writer.data)) }
    }
  }

  @Test func refusesDamagedFiles() throws {
    let (writer, folder) = try tinyGGUF()
    defer { try? FileManager.default.removeItem(at: folder) }
    let good = writer.data
    let file = try GGUFFile(data: good)
    #expect(file.tensors.count == 20)
    #expect(file["token_embd.weight"]?.shape == [96, 64])
    #expect(file.metadata["llama.block_count"] == .integer(2))
    // A slice of other data reads the same.
    #expect(try GGUFFile(data: (Data([1, 2, 3]) + good).dropFirst(3)).tensors.count == 20)
    for length in [0, 3, 10, 100, 1000, good.count / 2, good.count - 40] {
      #expect(throws: GGUFError.self) { try GGUFFile(data: Data(good.prefix(length))) }
    }
    // Random damage, mostly in the header, must never crash.
    var generator = SeededGenerator(seed: 5)
    for trial in 0..<3000 {
      var bad = good
      for _ in 0..<Int.random(in: 1...6, using: &generator) {
        let at = Int.random(in: 0..<(trial % 2 == 0 ? 300 : 3000), using: &generator)
        bad[at] = [0, 1, 255, 127, UInt8.random(in: 0...255, using: &generator)].randomElement(using: &generator)!
      }
      _ = try? GGUFFile(data: bad)
    }
    // Lists nested without end.
    var nested = Data("GGUF".utf8)
    nested.append(bytes([UInt32(3)]))
    nested.append(bytes([UInt64(0), UInt64(1), UInt64(1)]))
    nested.append(contentsOf: "k".utf8)
    nested.append(bytes([UInt32(9)]))
    for _ in 0..<100_000 {
      nested.append(bytes([UInt32(9)]))
      nested.append(bytes([UInt64(1)]))
    }
    #expect(throws: GGUFError.self) { try GGUFFile(data: nested) }
  }

  @Test func findsOllamaModels() throws {
    let models = FileManager.default.temporaryDirectory.appendingPathComponent("ollama-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: models) }
    let manifests = models.appendingPathComponent("manifests/registry.ollama.ai/library/tiny")
    try FileManager.default.createDirectory(at: manifests, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(
      at: models.appendingPathComponent("blobs"), withIntermediateDirectories: true)
    let manifest = #"{"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:ab12"}]}"#
    try Data(manifest.utf8).write(to: manifests.appendingPathComponent("latest"))
    #expect(throws: GGUFError.self) { try Ollama.modelFile("tiny", models: models) }  // No weights.
    try Data([1]).write(to: models.appendingPathComponent("blobs/sha256-ab12"))
    for name in ["tiny", "tiny:latest", "library/tiny", "registry.ollama.ai/library/tiny"] {
      #expect(try Ollama.modelFile(name, models: models).lastPathComponent == "sha256-ab12")
    }
    for name in ["other", "tiny:9b", "..", "../tiny", "a:b:c", "", "tiny:.."] {
      #expect(throws: GGUFError.self) { try Ollama.modelFile(name, models: models) }
    }
    try Data(manifest.replacingOccurrences(of: "ab12", with: "../x").utf8)
      .write(to: manifests.appendingPathComponent("latest"))
    #expect(throws: GGUFError.self) { try Ollama.modelFile("tiny", models: models) }
  }
}

private let llamaFixtures = ProcessInfo.processInfo.environment["NABLA_GGUF_FIXTURES"]

private struct LlamaReference: Decodable {
  struct Text: Decodable {
    let bytes: [UInt8]
    let ids: [Int32]
  }
  struct Prompt: Decodable {
    let ids: [Int32]
    let greedy: [Int32]
    let logits: [Float]
  }
  let model: String
  let texts: [Text]
  let prompts: [Prompt]
}

/// The fixtures folder holds one folder for each model, made by `scripts/llama_cpp_reference.cpp`.
@Suite(.enabled(if: llamaFixtures != nil), .serialized) struct LlamaCppTests {
  /// The weights decode to what ggml decodes them to.
  private func compareWeights(_ file: GGUFFile, _ dump: Data) throws -> (Int, Float) {
    var (at, values, worst) = (0, 0, Float(0))
    var cached: (String, QuantizedWeight)?
    func read<T: BitwiseCopyable>(_ type: T.Type) -> T {
      defer { at += MemoryLayout<T>.size }
      return dump.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: T.self) }
    }
    while at < dump.count {
      let length = Int(read(UInt32.self))
      let name = String(decoding: dump[at..<at + length], as: UTF8.self)
      at += length
      let (first, count, columns) = (Int(read(UInt64.self)), Int(read(UInt64.self)), Int(read(UInt64.self)))
      if cached?.0 != name {
        let tensor = try #require(file[name])
        let format = try #require(QuantizedWeight.Format(rawValue: tensor.type))
        cached = (name, try QuantizedWeight(
          format: format, outputs: tensor.shape[0], inputs: tensor.shape[1], data: tensor.data))
      }
      let ours = cached!.1.rows(Array(first..<first + count))
      #expect(ours.count == count * columns)
      for value in ours {
        let theirs = read(Float.self)
        worst = max(worst, abs(value - theirs) / max(abs(theirs), 1))
      }
      values += ours.count
    }
    return (values, worst)
  }

  @Test func matchesLlamaCpp() throws {
    let root = URL(fileURLWithPath: llamaFixtures!)
    let clock = ContinuousClock()
    for name in try FileManager.default.contentsOfDirectory(atPath: root.path).sorted() {
      let folder = root.appendingPathComponent(name)
      guard let data = try? Data(contentsOf: folder.appendingPathComponent("reference.json")) else { continue }
      let reference = try JSONDecoder().decode(LlamaReference.self, from: data)
      let file = try GGUFFile(contentsOf: URL(fileURLWithPath: reference.model))
      let (values, worst) = try compareWeights(
        file, Data(contentsOf: folder.appendingPathComponent("weights.bin")))
      let types = Set(file.tensors.values.map(\.typeName)).sorted().joined(separator: " ")
      print("LLAMA \(name) [\(types)]: \(values) decoded weights, largest difference \(worst)")
      #expect(worst < 1e-6)

      var model: GGUFLanguageModel!
      let loading = try clock.measure { model = try GGUFLanguageModel(file) }
      let tokenizer = try #require(model.tokenizer)
      let tokenized = reference.texts.filter {
        tokenizer.encode(String(decoding: $0.bytes, as: UTF8.self)) == $0.ids
      }.count
      let promptIds = reference.prompts.map(\.ids)
      var (first, same, total, largest, tokens, seconds) = (0, 0, 0, Float(0), 0, 0.0)
      var correlations: [Float] = []
      for (i, prompt) in reference.prompts.enumerated() {
        var caches = model.newCaches()
        let scores = try model.logits(promptIds[i], caches: &caches).values
        let size = min(scores.count, prompt.logits.count)
        let difference = (0..<size).map { abs(scores[$0] - prompt.logits[$0]) }
        largest = max(largest, difference.max()!)
        let a = scores[0..<size], b = prompt.logits[0..<size]
        let (ma, mb) = (a.reduce(0, +) / Float(size), b.reduce(0, +) / Float(size))
        var (ab, aa, bb) = (Float(0), Float(0), Float(0))
        for (x, y) in zip(a, b) {
          ab += (x - ma) * (y - mb)
          aa += (x - ma) * (x - ma)
          bb += (y - mb) * (y - mb)
        }
        correlations.append(ab / (aa * bb).squareRoot())
        let best = { (v: ArraySlice<Float>) in v.indices.max { v[$0] < v[$1] }! }
        if best(a) == best(b) { first += 1 }
        var ids: [Int32] = []
        let time = try clock.measure {
          ids = try model.generate(tokens: prompt.ids, maxTokens: 60)
        }
        tokens += ids.count
        seconds += Double(time.components.seconds) + Double(time.components.attoseconds) / 1e18
        same += zip(ids, prompt.greedy).prefix { $0 == $1 }.count
        total += prompt.greedy.count
      }
      print("LLAMA \(name): load \(loading); token ids agree on \(tokenized)/\(reference.texts.count) texts; first choice \(first)/\(reference.prompts.count); score correlation at least \(correlations.min()!), largest difference \(largest); greedy tokens alike before parting \(same)/\(total); \(Int(Double(tokens) / seconds)) tokens/s")
      #expect(correlations.min()! > 0.99)
      // With nothing quantized, neither side rounds the activations, so the tokens are the same.
      if file.tensors.values.allSatisfy({ $0.type <= 1 }) { #expect(same == total) }
    }
  }
}
