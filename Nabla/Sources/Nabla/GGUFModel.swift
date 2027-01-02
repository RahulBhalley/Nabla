import Foundation

// A Llama or Qwen2 style model run from one GGUF file, with its weights left quantized.

private struct QuantizedBlock {
  var attentionNorm: RMSNorm
  var query, key, value, output: QuantizedWeight
  var queryBias, keyBias, valueBias: Tensor<Float>?
  var feedForwardNorm: RMSNorm
  var gate, up, down: QuantizedWeight
}

public struct GGUFLanguageModel: TextGenerator {
  public let configuration: ModelConfiguration
  public let tokenizer: Tokenizer?
  private let embedding: QuantizedWeight
  private let head: QuantizedWeight
  private let blocks: [QuantizedBlock]
  private let norm: RMSNorm

  public init(contentsOf url: URL) throws {
    try self.init(GGUFFile(contentsOf: url))
  }

  public init(_ file: GGUFFile) throws {
    func text(_ key: String) throws -> String {
      guard let value = file.metadata[key]?.text else { throw GGUFError.missing(key) }
      return value
    }
    let architecture = try text("general.architecture")
    guard architecture == "llama" || architecture == "qwen2" else {
      throw GGUFError.unsupported("a \(architecture) model")
    }
    func number(_ key: String, _ fallback: Int? = nil) throws -> Int {
      if let value = file.metadata["\(architecture).\(key)"]?.integer { return Int(value) }
      guard let fallback else { throw GGUFError.missing("\(architecture).\(key)") }
      return fallback
    }
    let width = try number("embedding_length")
    let heads = try number("attention.head_count")
    guard heads > 0 else { throw GGUFError.damaged("it has no attention heads") }
    let headSize = try number("attention.key_length", width / heads)
    guard try number("rope.dimension_count", headSize) == headSize else {
      throw GGUFError.unsupported("rotating part of each head")
    }
    if let scaling = file.metadata["\(architecture).rope.scaling.type"]?.text, scaling != "none" {
      throw GGUFError.unsupported("\(scaling) rotary scaling")
    }
    guard let words = file.metadata["tokenizer.ggml.tokens"]?.list else {
      throw GGUFError.missing("tokenizer")
    }

    // The settings in the form of config.json, so that they are checked in one place.
    var settings: [String: Any] = [
      "model_type": architecture,
      // Weights may be padded beyond the tokens that have names.
      "vocab_size": file["token_embd.weight"]?.shape.first ?? words.count,
      "hidden_size": width,
      "intermediate_size": try number("feed_forward_length"),
      "num_hidden_layers": try number("block_count"),
      "num_attention_heads": heads,
      "num_key_value_heads": try number("attention.head_count_kv", heads),
      "head_dim": headSize,
      "max_position_embeddings": try number("context_length"),
      "tie_word_embeddings": file["output.weight"] == nil,
      "rms_norm_eps": file.metadata["\(architecture).attention.layer_norm_rms_epsilon"]?.number ?? 1e-5,
      "rope_theta": file.metadata["\(architecture).rope.freq_base"]?.number ?? 10_000,
    ]
    if let end = file.metadata["tokenizer.ggml.eos_token_id"]?.integer {
      settings["eos_token_id"] = Int(end)
    }
    var configuration = try ModelConfiguration(data: JSONSerialization.data(withJSONObject: settings))
    let tokenizer = try Tokenizer(gguf: file)
    if let end = tokenizer.endOfText { configuration.endTokens.insert(end) }
    self.configuration = configuration
    self.tokenizer = tokenizer
    let c = configuration

    func tensor(_ name: String, _ shape: [Int]) throws -> GGUFFile.Tensor {
      guard let found = file[name] else { throw GGUFError.missing(name) }
      guard found.shape == shape else {
        throw GGUFError.damaged("\(name) is \(found.shape), not \(shape)")
      }
      return found
    }
    func weight(_ name: String, _ outputs: Int, _ inputs: Int, order: [Int]? = nil) throws
      -> QuantizedWeight
    {
      let found = try tensor(name, [outputs, inputs])
      guard let format = QuantizedWeight.Format(rawValue: found.type) else {
        throw GGUFError.unsupported("\(name) stored as \(found.typeName)")
      }
      var data = found.data
      if let order {
        let row = found.data.count / outputs
        data = Data(capacity: found.data.count)
        for from in order {
          let start = found.data.startIndex + from * row
          data.append(found.data[start..<start + row])
        }
      }
      return try QuantizedWeight(format: format, outputs: outputs, inputs: inputs, data: data)
    }
    func vector(_ name: String, _ size: Int) throws -> Tensor<Float> {
      let found = try tensor(name, [size])
      guard found.type == 0 else { throw GGUFError.unsupported("\(name) stored as \(found.typeName)") }
      return Tensor(
        shape: [size],
        values: found.data.withUnsafeBytes { bytes in
          (0..<size).map { bytes.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) }
        })
    }
    /// llama.cpp reorders the rows of Llama's query and key weights, so that rotation can work
    /// on neighbours. Row `h, p, j` of the published weight is row `h, j, p` of the file.
    func published(_ count: Int) -> [Int]? {
      guard architecture == "llama" else { return nil }
      let half = c.headSize / 2
      return (0..<count * c.headSize).map { i in
        let (head, rest) = (i / c.headSize, i % c.headSize)
        return head * c.headSize + 2 * (rest % half) + rest / half
      }
    }

    embedding = try weight("token_embd.weight", c.vocabularySize, c.hiddenSize)
    head = c.tiedEmbeddings ? embedding : try weight("output.weight", c.vocabularySize, c.hiddenSize)
    let (queries, keys) = (c.heads * c.headSize, c.keyHeads * c.headSize)
    blocks = try (0..<c.layers).map { layer in
      let p = "blk.\(layer)."
      var before = RMSNorm(dimensions: c.hiddenSize, epsilon: c.normEpsilon)
      before.scale = try vector(p + "attn_norm.weight", c.hiddenSize)
      var after = RMSNorm(dimensions: c.hiddenSize, epsilon: c.normEpsilon)
      after.scale = try vector(p + "ffn_norm.weight", c.hiddenSize)
      let biases = file[p + "attn_q.bias"] != nil
      if c.projectionBias != biases { throw GGUFError.unsupported("this arrangement of biases") }
      return QuantizedBlock(
        attentionNorm: before,
        query: try weight(p + "attn_q.weight", queries, c.hiddenSize, order: published(c.heads)),
        key: try weight(p + "attn_k.weight", keys, c.hiddenSize, order: published(c.keyHeads)),
        value: try weight(p + "attn_v.weight", keys, c.hiddenSize),
        output: try weight(p + "attn_output.weight", c.hiddenSize, queries),
        queryBias: biases ? try vector(p + "attn_q.bias", queries) : nil,
        keyBias: biases ? try vector(p + "attn_k.bias", keys) : nil,
        valueBias: biases ? try vector(p + "attn_v.bias", keys) : nil,
        feedForwardNorm: after,
        gate: try weight(p + "ffn_gate.weight", c.intermediateSize, c.hiddenSize),
        up: try weight(p + "ffn_up.weight", c.intermediateSize, c.hiddenSize),
        down: try weight(p + "ffn_down.weight", c.hiddenSize, c.intermediateSize))
    }
    var norm = RMSNorm(dimensions: c.hiddenSize, epsilon: c.normEpsilon)
    norm.scale = try vector("output_norm.weight", c.hiddenSize)
    self.norm = norm
  }

  public func newCaches() -> [KeyValueCache] {
    Array(repeating: KeyValueCache(), count: blocks.count)
  }

  public func logits(_ ids: [Int32], caches: inout [KeyValueCache]) throws -> Tensor<Float> {
    precondition(!ids.isEmpty && caches.count == blocks.count, "logits needs tokens and caches")
    let c = configuration
    if let bad = ids.first(where: { $0 < 0 || $0 >= c.vocabularySize }) {
      throw LanguageModelError.badToken(bad)
    }
    guard caches[0].count + ids.count <= c.contextLength else {
      throw LanguageModelError.tooLong(limit: c.contextLength)
    }
    let n = ids.count
    var x = Tensor<Float>(shape: [n, c.hiddenSize], values: embedding.rows(ids.map(Int.init)))
    for (i, block) in blocks.enumerated() {
      let offset = caches[i].count
      let normed = block.attentionNorm(x)
      func heads(_ weight: QuantizedWeight, _ bias: Tensor<Float>?, _ count: Int) -> Tensor<Float> {
        var result = weight.multiply(normed)
        if let bias { result = result + bias }
        return result.reshaped(to: [1, n, count, c.headSize]).transposed([0, 2, 1, 3])
      }
      let q = heads(block.query, block.queryBias, c.heads)
        .rotated(offset: offset, base: c.rotaryBase)
      let k = heads(block.key, block.keyBias, c.keyHeads)
        .rotated(offset: offset, base: c.rotaryBase)
      let (keys, values) = caches[i].append(keys: k, values: heads(block.value, block.valueBias, c.keyHeads))
      let attended = scaledDotProductAttention(q, keys, values, causal: true)
        .transposed([0, 2, 1, 3]).reshaped(to: [n, c.heads * c.headSize])
      x = x + block.output.multiply(attended)
      let second = block.feedForwardNorm(x)
      x = x + block.down.multiply(block.gate.multiply(second).silu() * block.up.multiply(second))
    }
    return head.multiply(norm(x.slice(n - 1..<n, axis: 0))).reshaped(to: [c.vocabularySize])
  }
}

extension Tokenizer {
  /// The tokenizer inside a GGUF file, for the byte-level kinds that `tokenizer.json` also has.
  public init(gguf file: GGUFFile) throws {
    let m = file.metadata
    guard m["tokenizer.ggml.model"]?.text == "gpt2",
      let words = m["tokenizer.ggml.tokens"]?.list?.compactMap(\.text),
      let merges = m["tokenizer.ggml.merges"]?.list?.compactMap(\.text)
    else { throw GGUFError.unsupported("a tokenizer other than byte pair encoding") }
    if m["tokenizer.ggml.add_bos_token"]?.flag == true {
      throw GGUFError.unsupported("a start token added to every text")
    }
    let kinds = m["tokenizer.ggml.token_type"]?.list?.compactMap(\.integer) ?? []
    var vocabulary: [String: Int] = [:]
    var added: [[String: Any]] = []
    for (id, word) in words.enumerated() {
      switch id < kinds.count ? kinds[id] : 1 {
      case 3, 4:  // Control tokens and others added to the vocabulary.
        added.append(["id": id, "content": word, "special": kinds[id] == 3])
      case 5: continue  // Unused.
      default: vocabulary[word] = id
      }
    }
    let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false]
    var description: [String: Any] = [
      "model": ["type": "BPE", "vocab": vocabulary, "merges": merges], "added_tokens": added,
    ]
    switch m["tokenizer.ggml.pre"]?.text ?? "gpt-2" {
    case "gpt-2": description["pre_tokenizer"] = byteLevel
    case "smollm":
      description["pre_tokenizer"] = [
        "type": "Sequence",
        "pretokenizers": [["type": "Digits", "individual_digits": true], byteLevel],
      ]
    case "qwen2":
      description["normalizer"] = ["type": "NFC"]
      description["pre_tokenizer"] = [
        "type": "Sequence",
        "pretokenizers": [
          [
            "type": "Split", "behavior": "Isolated",
            "pattern": [
              "Regex":
                #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
            ],
          ],
          ["type": "ByteLevel", "add_prefix_space": false, "use_regex": false],
        ],
      ]
    case let other: throw GGUFError.unsupported("the \(other) pre-tokenizer")
    }
    var settings: [String: Any] = [:]
    if let template = m["tokenizer.chat_template"]?.text { settings["chat_template"] = template }
    if let end = m["tokenizer.ggml.eos_token_id"]?.integer, end >= 0, end < words.count {
      settings["eos_token"] = words[Int(end)]
    }
    try self.init(
      data: JSONSerialization.data(withJSONObject: description),
      config: JSONSerialization.data(withJSONObject: settings))
  }
}
