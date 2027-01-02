import Foundation

// Running a published Llama or Qwen2 style model from its folder: config.json, safetensors
// weights and tokenizer files. Every setting that would change the result is read, and any we
// do not reproduce is refused.

public enum LanguageModelError: Error, CustomStringConvertible, Equatable {
  case badConfiguration(String)
  case unsupported(String)
  case noTokenizer
  case badToken(Int32)
  case tooLong(limit: Int)

  public var description: String {
    switch self {
    case .badConfiguration(let why): return "the model's config.json \(why)"
    case .unsupported(let what): return "\(what) is not supported"
    case .noTokenizer: return "the model folder has no tokenizer.json"
    case .badToken(let id): return "the model has no token \(id)"
    case .tooLong(let limit): return "the text is longer than the model's \(limit) tokens"
    }
  }
}

/// The settings in `config.json` that shape a model.
public struct ModelConfiguration: Sendable, Equatable {
  public var vocabularySize: Int
  public var hiddenSize: Int
  public var intermediateSize: Int
  public var layers: Int
  public var heads: Int
  public var keyHeads: Int
  public var headSize: Int
  public var normEpsilon: Float
  public var rotaryBase: Float
  public var contextLength: Int
  public var tiedEmbeddings: Bool
  /// Whether the query, key and value weights, and the output weight, have biases.
  public var projectionBias: Bool
  public var outputBias: Bool
  public var endTokens: Set<Int32>

  public init(data: Data) throws {
    guard let file = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
      throw LanguageModelError.badConfiguration("is not a JSON object")
    }
    let type = file["model_type"] as? String ?? "unnamed"
    guard type == "llama" || type == "qwen2" else {
      throw LanguageModelError.unsupported("a \(type) model")
    }
    func size(_ key: String, _ fallback: Int? = nil) throws -> Int {
      guard let value = file[key] as? Int ?? fallback else {
        throw LanguageModelError.badConfiguration("lacks \(key)")
      }
      guard value > 0 && value <= 1 << 24 else {
        throw LanguageModelError.badConfiguration("has \(key) \(value)")
      }
      return value
    }
    func flag(_ key: String, _ fallback: Bool) -> Bool { file[key] as? Bool ?? fallback }

    vocabularySize = try size("vocab_size")
    hiddenSize = try size("hidden_size")
    intermediateSize = try size("intermediate_size")
    layers = try size("num_hidden_layers")
    heads = try size("num_attention_heads")
    keyHeads = try size("num_key_value_heads", heads)
    headSize = try size("head_dim", hiddenSize / heads)
    contextLength = try size("max_position_embeddings")
    guard heads % keyHeads == 0, headSize % 2 == 0, layers <= 1000 else {
      throw LanguageModelError.badConfiguration("has heads or layers that do not fit together")
    }
    normEpsilon = Float(file["rms_norm_eps"] as? Double ?? 1e-6)

    let activation = file["hidden_act"] as? String ?? "silu"
    guard activation == "silu" else { throw LanguageModelError.unsupported("\(activation) activation") }
    if flag("use_sliding_window", false) { throw LanguageModelError.unsupported("a sliding window") }
    // Newer files gather the rotary settings in one place.
    let rope = file["rope_parameters"] as? [String: Any]
    if let scaling = file["rope_scaling"] as? [String: Any] ?? rope {
      let kind = scaling["rope_type"] as? String ?? scaling["type"] as? String ?? "default"
      guard kind == "default" else { throw LanguageModelError.unsupported("\(kind) rotary scaling") }
    }
    if flag("rope_interleaved", false) { throw LanguageModelError.unsupported("interleaved rotation") }
    rotaryBase = Float(rope?["rope_theta"] as? Double ?? file["rope_theta"] as? Double ?? 10_000)

    tiedEmbeddings = flag("tie_word_embeddings", type == "qwen2")
    // Qwen2 always has biases on the query, key and value, and never on the output.
    projectionBias = type == "qwen2" || flag("attention_bias", false)
    outputBias = type == "llama" && flag("attention_bias", false)
    if flag("mlp_bias", false) { throw LanguageModelError.unsupported("a bias in the feed-forward") }

    let end = file["eos_token_id"]
    endTokens = Set(((end as? [Int]) ?? (end as? Int).map { [$0] } ?? []).compactMap(Int32.init(exactly:)))
  }
}

/// What it takes to write text: the scores of the next token, and a tokenizer. Everything else,
/// from sampling to chat, follows from these.
public protocol TextGenerator {
  var configuration: ModelConfiguration { get }
  var tokenizer: Tokenizer? { get }
  func newCaches() -> [KeyValueCache]
  func logits(_ ids: [Int32], caches: inout [KeyValueCache]) throws -> Tensor<Float>
}

/// A Llama-style model with its tokenizer, ready to generate.
///
/// `Weight` is how its weights are held. `LanguageModel` uses `Float16`, half the memory.
public struct CausalLanguageModel<Weight: FloatingElement>: TextGenerator {
  public let configuration: ModelConfiguration
  public let tokenizer: Tokenizer?
  private var embedding: Tensor<Weight>
  private var blocks: [DecoderBlock<Weight>]
  private var norm: RMSNorm
  private var head: Tensor<Weight>

  /// Reads a folder laid out as on Hugging Face.
  public init(directory: URL) throws {
    var configuration = try ModelConfiguration(
      data: Data(contentsOf: directory.appendingPathComponent("config.json")))
    // The chat models name their end of turn here.
    let generation = directory.appendingPathComponent("generation_config.json")
    if let data = try? Data(contentsOf: generation),
      let settings = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    {
      let end = settings["eos_token_id"]
      configuration.endTokens.formUnion(
        ((end as? [Int]) ?? (end as? Int).map { [$0] } ?? []).compactMap(Int32.init(exactly:)))
    }
    if FileManager.default.fileExists(
      atPath: directory.appendingPathComponent("tokenizer.json").path)
    {
      let tokenizer = try Tokenizer(directory: directory)
      self.tokenizer = tokenizer
      if let end = tokenizer.endOfText { configuration.endTokens.insert(end) }
    } else {
      tokenizer = nil
    }
    self.configuration = configuration

    let file = try SafeTensors(contentsOf: directory)
    let c = configuration
    func tensor(_ name: String, _ shape: [Int]) throws -> SafeTensor {
      guard let found = file[name] else { throw SafeTensorsError.missing([name]) }
      guard found.shape == shape else {
        throw SafeTensorsError.wrongShape(name: name, file: found.shape, model: shape)
      }
      return found
    }
    func vector(_ name: String, _ size: Int) throws -> Tensor<Float> {
      try tensor(name, [size]).tensor()
    }
    /// Published weights are [outputs, inputs]; ours are [inputs, outputs].
    func weight(_ name: String, _ outputs: Int, _ inputs: Int) throws -> Tensor<Weight> {
      let turned: Tensor<Weight> = try tensor(name + ".weight", [outputs, inputs])
        .tensor(of: Weight.self).transposed()
      turned.keepOnGPU()
      return turned
    }

    let embedding: Tensor<Weight> = try tensor(
      "model.embed_tokens.weight", [c.vocabularySize, c.hiddenSize]
    ).tensor(of: Weight.self)
    embedding.keepOnGPU()
    self.embedding = embedding
    if c.tiedEmbeddings {
      let turned = embedding.transposed()
      turned.keepOnGPU()
      head = turned
    } else {
      head = try weight("lm_head", c.vocabularySize, c.hiddenSize)
    }

    let (queries, keys) = (c.heads * c.headSize, c.keyHeads * c.headSize)
    blocks = try (0..<c.layers).map { layer in
      let prefix = "model.layers.\(layer)."
      var attention = GroupedQueryAttention(
        query: try weight(prefix + "self_attn.q_proj", queries, c.hiddenSize),
        key: try weight(prefix + "self_attn.k_proj", keys, c.hiddenSize),
        value: try weight(prefix + "self_attn.v_proj", keys, c.hiddenSize),
        output: try weight(prefix + "self_attn.o_proj", c.hiddenSize, queries),
        heads: c.heads, keyHeads: c.keyHeads, rotaryBase: c.rotaryBase)
      if c.projectionBias {
        attention.queryBias = try vector(prefix + "self_attn.q_proj.bias", queries)
        attention.keyBias = try vector(prefix + "self_attn.k_proj.bias", keys)
        attention.valueBias = try vector(prefix + "self_attn.v_proj.bias", keys)
      }
      if c.outputBias {
        attention.outputBias = try vector(prefix + "self_attn.o_proj.bias", c.hiddenSize)
      }
      var before = RMSNorm(dimensions: c.hiddenSize, epsilon: c.normEpsilon)
      before.scale = try vector(prefix + "input_layernorm.weight", c.hiddenSize)
      var after = RMSNorm(dimensions: c.hiddenSize, epsilon: c.normEpsilon)
      after.scale = try vector(prefix + "post_attention_layernorm.weight", c.hiddenSize)
      return DecoderBlock(
        attentionNorm: before, attention: attention, feedForwardNorm: after,
        feedForward: GatedFeedForward(
          gate: try weight(prefix + "mlp.gate_proj", c.intermediateSize, c.hiddenSize),
          up: try weight(prefix + "mlp.up_proj", c.intermediateSize, c.hiddenSize),
          down: try weight(prefix + "mlp.down_proj", c.hiddenSize, c.intermediateSize)))
    }
    norm = RMSNorm(dimensions: c.hiddenSize, epsilon: c.normEpsilon)
    norm.scale = try vector("model.norm.weight", c.hiddenSize)
  }

  /// A fresh memory of the text so far.
  public func newCaches() -> [KeyValueCache] {
    Array(repeating: KeyValueCache(), count: blocks.count)
  }

  /// The score of every token as the one to follow `ids`, which follow those in `caches`.
  public func logits(_ ids: [Int32], caches: inout [KeyValueCache]) throws -> Tensor<Float> {
    precondition(!ids.isEmpty && caches.count == blocks.count, "logits needs tokens and caches")
    if let bad = ids.first(where: { $0 < 0 || $0 >= configuration.vocabularySize }) {
      throw LanguageModelError.badToken(bad)
    }
    guard caches[0].count + ids.count <= configuration.contextLength else {
      throw LanguageModelError.tooLong(limit: configuration.contextLength)
    }
    var x = embedding.rows(ids).cast(to: Float.self)
      .reshaped(to: [1, ids.count, configuration.hiddenSize])
    for i in blocks.indices { x = blocks[i](x, cache: &caches[i]) }
    return norm(x.slice(ids.count - 1..<ids.count, axis: 1)).times(head)
      .reshaped(to: [configuration.vocabularySize])
  }
}

extension TextGenerator {
  /// The tokens that follow `prompt`, up to an end of text token, which is not returned.
  /// `onToken` sees each as it is chosen and can stop by returning false.
  ///
  /// A `repetitionPenalty` above 1 lowers the score of every token already in the text, as
  /// Hugging Face does it. Some models, Qwen among them, ask for one in their settings.
  public func generate(
    tokens prompt: [Int32], maxTokens: Int = 256, sampler: Sampler = .greedy, seed: UInt64 = 0,
    repetitionPenalty: Float = 1, onToken: (Int32) -> Bool = { _ in true }
  ) throws -> [Int32] {
    precondition(!prompt.isEmpty && maxTokens >= 0, "generation needs a prompt")
    var caches = newCaches()
    var generator = SeededGenerator(seed: seed)
    var result: [Int32] = []
    precondition(repetitionPenalty > 0, "a repetition penalty is positive")
    var seen = repetitionPenalty == 1 ? [] : Set(prompt)
    var next = prompt[...]
    // A long prompt is read in parts, which bounds the memory that it needs at once.
    var scores: Tensor<Float>?
    while result.count < maxTokens {
      while !next.isEmpty {
        scores = try logits(Array(next.prefix(512)), caches: &caches)
        next = next.dropFirst(512)
      }
      if !seen.isEmpty {
        var values = scores!.values
        for id in seen where id >= 0 && Int(id) < values.count {
          let value = values[Int(id)]
          values[Int(id)] = value > 0 ? value / repetitionPenalty : value * repetitionPenalty
        }
        scores = Tensor(shape: scores!.shape, values: values)
      }
      let token = sampler(scores!, using: &generator).values[0]
      if configuration.endTokens.contains(token) { break }
      result.append(token)
      if !seen.isEmpty { seen.insert(token) }
      if !onToken(token) || caches[0].count >= configuration.contextLength { break }
      next = [token][...]
    }
    return result
  }

  /// Answers a conversation. `onText` receives the reply as it is written.
  public func reply(
    to messages: [ChatMessage], maxTokens: Int = 256, sampler: Sampler = .greedy, seed: UInt64 = 0,
    repetitionPenalty: Float = 1, onText: (String) -> Void = { _ in }
  ) throws -> String {
    guard let tokenizer else { throw LanguageModelError.noTokenizer }
    return try write(
      tokenizer.encode(tokenizer.chatText(messages)), tokenizer, maxTokens: maxTokens,
      sampler: sampler, seed: seed,
      repetitionPenalty: repetitionPenalty, onText: onText)
  }

  /// Answers one question.
  public func generate(
    _ prompt: String, maxTokens: Int = 256, sampler: Sampler = .greedy, seed: UInt64 = 0,
    repetitionPenalty: Float = 1, onText: (String) -> Void = { _ in }
  ) throws -> String {
    try reply(
      to: [.user(prompt)], maxTokens: maxTokens, sampler: sampler, seed: seed,
      repetitionPenalty: repetitionPenalty, onText: onText)
  }

  /// Continues `text` as it is, without the chat form.
  public func complete(
    _ text: String, maxTokens: Int = 256, sampler: Sampler = .greedy, seed: UInt64 = 0,
    repetitionPenalty: Float = 1, onText: (String) -> Void = { _ in }
  ) throws -> String {
    guard let tokenizer else { throw LanguageModelError.noTokenizer }
    var ids = tokenizer.encode(text)
    if ids.isEmpty, let start = tokenizer.startOfText ?? tokenizer.endOfText { ids = [start] }
    return try write(
      ids, tokenizer, maxTokens: maxTokens, sampler: sampler, seed: seed,
      repetitionPenalty: repetitionPenalty, onText: onText)
  }

  private func write(
    _ prompt: [Int32], _ tokenizer: Tokenizer, maxTokens: Int, sampler: Sampler, seed: UInt64,
    repetitionPenalty: Float, onText: (String) -> Void
  ) throws -> String {
    var decoder = StreamingDecoder(tokenizer)
    var text = ""
    func emit(_ piece: String) {
      if piece.isEmpty { return }
      text += piece
      onText(piece)
    }
    _ = try generate(
      tokens: prompt, maxTokens: maxTokens, sampler: sampler, seed: seed,
      repetitionPenalty: repetitionPenalty
    ) { token in
      emit(decoder.add(token))
      return true
    }
    emit(decoder.finish())
    return text
  }
}

/// A published model with `Float16` weights.
public typealias LanguageModel = CausalLanguageModel<Float16>
