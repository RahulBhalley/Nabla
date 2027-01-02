import Foundation
import Nabla
import Testing

/// Writes a tiny Llama-style model folder, without a tokenizer.
private func tinyFolder(
  config change: (inout [String: Any]) -> Void = { _ in },
  weights alter: (inout [String: Tensor<Float>]) -> Void = { _ in }
) throws -> URL {
  var config: [String: Any] = [
    "model_type": "llama", "vocab_size": 11, "hidden_size": 8, "intermediate_size": 12,
    "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
    "max_position_embeddings": 16, "tie_word_embeddings": true,
  ]
  var generator = SeededGenerator(seed: 1)
  func random(_ shape: [Int]) -> Tensor<Float> {
    .randomNormal(shape, using: &generator)
  }
  var weights = ["model.embed_tokens.weight": random([11, 8]), "model.norm.weight": random([8])]
  for layer in 0..<2 {
    let p = "model.layers.\(layer)."
    weights[p + "input_layernorm.weight"] = random([8])
    weights[p + "post_attention_layernorm.weight"] = random([8])
    for (name, shape) in [
      ("self_attn.q_proj", [8, 8]), ("self_attn.k_proj", [4, 8]), ("self_attn.v_proj", [4, 8]),
      ("self_attn.o_proj", [8, 8]), ("mlp.gate_proj", [12, 8]), ("mlp.up_proj", [12, 8]),
      ("mlp.down_proj", [8, 12]),
    ] {
      weights[p + name + ".weight"] = random(shape)
    }
  }
  change(&config)
  alter(&weights)
  let folder = FileManager.default.temporaryDirectory
    .appendingPathComponent("nabla-model-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
  try JSONSerialization.data(withJSONObject: config)
    .write(to: folder.appendingPathComponent("config.json"))
  try SafeTensors.write(
    weights.mapValues { SafeTensor($0) }, to: folder.appendingPathComponent("model.safetensors"))
  return folder
}

private func load<Result>(
  _ folder: URL, _ body: (CausalLanguageModel<Float>) throws -> Result
) throws -> Result {
  defer { try? FileManager.default.removeItem(at: folder) }
  return try body(CausalLanguageModel<Float>(directory: folder))
}

@Suite struct LanguageModelTests {
  /// Reading a text at once, or a token at a time with the cache, gives the same scores.
  @Test func cacheMatchesWholeText() throws {
    try load(tinyFolder()) { model in
      let ids: [Int32] = [3, 1, 4, 1, 5, 9, 2, 6]
      var all = model.newCaches()
      let whole = try model.logits(ids, caches: &all).values
      var caches = model.newCaches()
      var parts = try model.logits(Array(ids.prefix(3)), caches: &caches)
      for id in ids.dropFirst(3) { parts = try model.logits([id], caches: &caches) }
      #expect(zip(whole, parts.values).allSatisfy { abs($0 - $1) < 1e-4 })
    }
  }

  @Test func generates() throws {
    let first = try load(tinyFolder()) { model -> [Int32] in
      var seen: [Int32] = []
      let ids = try model.generate(tokens: [1, 2], maxTokens: 5) { seen.append($0); return true }
      #expect(ids == seen && ids.count == 5)
      let none = try model.generate(tokens: [1, 2], maxTokens: 0)
      #expect(none == [])
      // The callback can stop it.
      let stopped = try model.generate(tokens: [1, 2], maxTokens: 5, onToken: { _ in false })
      #expect(stopped.count == 1)
      // It stops where the context ends.
      let full = try model.generate(tokens: [1, 2], maxTokens: 100)
      #expect(full.count == 15)
      // The same seed gives the same text.
      let sampler = Sampler(temperature: 2)
      let a = try model.generate(tokens: [1], maxTokens: 8, sampler: sampler, seed: 7)
      let b = try model.generate(tokens: [1], maxTokens: 8, sampler: sampler, seed: 7)
      #expect(a == b)
      #expect(throws: LanguageModelError.noTokenizer) { try model.generate("hi") }
      return ids
    }
    // The same weights again, naming the first token as the end of the text.
    try load(tinyFolder(config: { $0["eos_token_id"] = Int(first[0]) })) { model in
      let ids = try model.generate(tokens: [1, 2], maxTokens: 5)
      #expect(ids == [])
    }
  }

  @Test func refusesBadInput() throws {
    try load(tinyFolder()) { model in
      var caches = model.newCaches()
      #expect(throws: LanguageModelError.badToken(11)) { try model.logits([11], caches: &caches) }
      #expect(throws: LanguageModelError.badToken(-1)) { try model.logits([-1], caches: &caches) }
      #expect(throws: LanguageModelError.tooLong(limit: 16)) {
        try model.logits(Array(repeating: 1, count: 17), caches: &caches)
      }
    }
  }

  @Test func refusesBadFolders() throws {
    let configs: [(inout [String: Any]) -> Void] = [
      { $0["model_type"] = "mamba" },
      { $0["hidden_size"] = nil },
      { $0["hidden_size"] = -8 },
      { $0["vocab_size"] = 1 << 40 },
      { $0["num_key_value_heads"] = 3 },
      { $0["num_hidden_layers"] = 3 },  // a layer with no weights
      { $0["hidden_act"] = "gelu" },
      { $0["rope_scaling"] = ["rope_type": "llama3", "factor": 8] },
      { $0["use_sliding_window"] = true },
      { $0["mlp_bias"] = true },
      { $0["attention_bias"] = true },  // biases that are not there
      { $0["tie_word_embeddings"] = false },
    ]
    for change in configs {
      #expect(throws: (any Error).self) { try load(tinyFolder(config: change)) { _ in } }
    }
    #expect(throws: SafeTensorsError.self) {
      try load(tinyFolder(weights: { $0["model.norm.weight"] = Tensor<Float>(shape: [9], values: Array(repeating: 0, count: 9)) })) { _ in }
    }
    let missing = FileManager.default.temporaryDirectory.appendingPathComponent("nabla-none")
    #expect(throws: (any Error).self) { try LanguageModel(directory: missing) }
  }
}

private let modelFixtures = ProcessInfo.processInfo.environment["NABLA_MODEL_FIXTURES"]

private struct ModelFixtures: Decodable {
  struct Model: Decodable {
    let folder: String
    let prompts: [[Int32]]
    let logits: [[Float]]
    let greedy: [[Int32]]
    let penalized: [[Int32]]
  }
  let models: [Model]
}

@Suite(.enabled(if: modelFixtures != nil), .serialized) struct LanguageModelFixturesTests {
  private func compare<Weight: FloatingElement>(
    _ weight: Weight.Type, _ entry: ModelFixtures.Model, exact: Bool
  ) throws {
    let clock = ContinuousClock()
    let name = "\((entry.folder as NSString).lastPathComponent) \(Weight.self)"
    var model: CausalLanguageModel<Weight>!
    let loading = try clock.measure {
      model = try CausalLanguageModel<Weight>(directory: URL(fileURLWithPath: entry.folder))
    }
    var (worst, worstBest, same, total, seconds) = (Float(0), 0, 0, 0, 0.0)
    for (i, prompt) in entry.prompts.enumerated() {
      var caches = model.newCaches()
      var scores: [Float] = []
      for start in stride(from: 0, to: prompt.count, by: 512) {
        scores = try model.logits(Array(prompt[start..<min(start + 512, prompt.count)]), caches: &caches).values
      }
      let theirs = entry.logits[i]
      #expect(scores.count == theirs.count)
      worst = max(worst, zip(scores, theirs).reduce(0) { max($0, abs($1.0 - $1.1)) })
      let best = theirs.indices.max { theirs[$0] < theirs[$1] }!
      if scores.indices.max(by: { scores[$0] < scores[$1] })! == best { worstBest += 1 }

      var ids: [Int32] = []
      let time = try clock.measure {
        ids = try model.generate(tokens: prompt, maxTokens: entry.greedy[i].count)
      }
      seconds += Double(time.components.seconds) + Double(time.components.attoseconds) / 1e18
      // Generation stops at an end token, which the reference was told to run past.
      let agree = zip(ids, entry.greedy[i]).prefix { $0 == $1 }.count
      let end = entry.greedy[i].firstIndex { model.configuration.endTokens.contains($0) }
      total += end ?? entry.greedy[i].count
      same += agree
      if exact {
        let ids = try model.generate(
          tokens: prompt, maxTokens: entry.penalized[i].count, repetitionPenalty: 1.3)
        let reference = entry.penalized[i].prefix { !model.configuration.endTokens.contains($0) }
        #expect(ids == Array(reference), "\(name) prompt \(i) with a repetition penalty")
      }
      if exact { #expect(ids == Array(entry.greedy[i].prefix(end ?? entry.greedy[i].count)), "\(name) prompt \(i)") }
    }
    print("MODEL \(name): load \(loading); largest score difference \(worst); first choice agrees \(worstBest)/\(entry.prompts.count); greedy tokens \(same)/\(total) identical; \(Int(Double(same) / seconds)) tokens/s")
    if exact { #expect(worst < 2e-3 && same == total) }
  }

  @Test func matchesTransformers() throws {
    let f = try JSONDecoder().decode(
      ModelFixtures.self, from: Data(contentsOf: URL(fileURLWithPath: modelFixtures!)))
    for entry in f.models {
      try compare(Float.self, entry, exact: true)
      // Half the memory, and the weights are rounded, so long replies can part ways.
      try compare(Float16.self, entry, exact: false)
    }
  }
}
