import Foundation
import Nabla

// Fetch, look at and talk to published Llama and Qwen2 style models.
//
//   scripts/swiftw run -c release nabla-cli pull <model>
//
// <model> can also be a .gguf file, or ollama:<name> for one that Ollama already has.
//
//   scripts/swiftw run -c release nabla-cli inspect <model> [--tensors]
//   scripts/swiftw run -c release nabla-cli run <model> [question] [--temperature 0.7]
//       [--max-tokens 256] [--repetition-penalty 1.1] [--system "..."] [--stats]
//
// <model> is a name on the Hub, such as Qwen/Qwen2.5-0.5B-Instruct, or a folder.

var arguments = Array(CommandLine.arguments.dropFirst())

func fail(_ message: String) -> Never {
  FileHandle.standardError.write(Data((message + "\n").utf8))
  exit(1)
}

@MainActor func option(_ name: String) -> String? {
  guard let at = arguments.firstIndex(of: name) else { return nil }
  guard at + 1 < arguments.count else { fail("\(name) needs a value") }
  let value = arguments[at + 1]
  arguments.removeSubrange(at...at + 1)
  return value
}

var temperature: Float = 0
var maxTokens = 256
var penalty: Float = 1
if let text = option("--repetition-penalty") {
  guard let value = Float(text), value > 0, value.isFinite else { fail("bad penalty \(text)") }
  penalty = value
}
if let text = option("--temperature") {
  guard let value = Float(text), value >= 0, value.isFinite else { fail("bad temperature \(text)") }
  temperature = value
}
if let text = option("--max-tokens") {
  guard let value = Int(text), value >= 0 else { fail("bad token count \(text)") }
  maxTokens = value
}
let system = option("--system")
let revision = option("--revision") ?? "main"
let stats = arguments.contains("--stats")
let showTensors = arguments.contains("--tensors")
let update = arguments.contains("--update")
arguments.removeAll { ["--stats", "--tensors", "--update"].contains($0) }
let usage = """
  usage: nabla-cli pull <model> [--revision r] [--update]
         nabla-cli inspect <model> [--revision r] [--tensors]
         nabla-cli run <model> [question] [--temperature t] [--max-tokens n]
                       [--repetition-penalty p] [--system s] [--stats]
  <model> is a name such as Qwen/Qwen2.5-0.5B-Instruct, a folder, a .gguf file,
  or ollama:<name>.
  """
guard arguments.count >= 2, ["pull", "inspect", "run"].contains(arguments[0]) else { fail(usage) }
let (command, source) = (arguments[0], arguments[1])
let question = arguments.dropFirst(2).joined(separator: " ")
if let flag = arguments.first(where: { $0.hasPrefix("--") }) { fail("unknown option \(flag)\n\(usage)") }

func peakMegabytes() -> Int {
  var usage = rusage()
  getrusage(RUSAGE_SELF, &usage)
  return usage.ru_maxrss / 1_000_000
}

func seconds(_ duration: Duration) -> Double {
  Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
}

/// A folder that is there, otherwise a name on the Hub.
func isFolder(_ path: String) -> Bool {
  var directory: ObjCBool = false
  return FileManager.default.fileExists(atPath: path, isDirectory: &directory) && directory.boolValue
}

@Sendable func megabytes(_ bytes: Int64) -> String { String(format: "%.0f MB", Double(bytes) / 1e6) }

/// The folder of the model, fetching it from the Hub if need be.
func fetched() async throws -> URL {
  if isFolder(source) { return URL(fileURLWithPath: source) }
  let tty = isatty(2) != 0
  let folder = try await ModelHub().download(source, revision: revision, update: update) {
    done, total in
    let line = "downloading \(megabytes(done)) of \(megabytes(total))"
    // A terminal gets one line that changes; a log gets only the end.
    if tty {
      FileHandle.standardError.write(Data("\r\(line)\(done == total ? "\n" : "")".utf8))
    } else if done == total {
      FileHandle.standardError.write(Data((line + "\n").utf8))
    }
  }
  return folder
}

/// The GGUF file that was named, if one was.
func ggufFile() throws -> URL? {
  if source.hasPrefix("ollama:") { return try Ollama.modelFile(String(source.dropFirst(7))) }
  return source.hasSuffix(".gguf") ? URL(fileURLWithPath: source) : nil
}

func inspect(gguf url: URL) throws {
  let file = try GGUFFile(contentsOf: url)
  let tensors = file.tensors.values
  let parameters = tensors.reduce(0) { $0 + $1.shape.reduce(1, *) }
  let bytes = tensors.reduce(0) { $0 + Int64($1.data.count) }
  let types = Set(tensors.map(\.typeName)).sorted().joined(separator: ", ")
  print("\(file.metadata["general.architecture"]?.text ?? "unnamed") model in \(url.path)")
  print("\(tensors.count) tensors, \(parameters) parameters, stored as \(types), \(megabytes(bytes))")
  do {
    _ = try GGUFLanguageModel(file)
    print("supported: yes")
  } catch {
    print("supported: no. \(error)")
  }
  if showTensors {
    for t in tensors.sorted(by: { $0.name.localizedStandardCompare($1.name) == .orderedAscending }) {
      print("  \(t.name) \(t.typeName) \(t.shape)")
    }
  }
}

/// The configuration, the tensors and what they take, without downloading the weights.
func inspect() async throws {
  let hub = ModelHub()
  let config: Data
  var tensors: [TensorDescription] = []
  var total: Int64 = 0
  if isFolder(source) {
    let folder = URL(fileURLWithPath: source)
    config = try Data(contentsOf: folder.appendingPathComponent("config.json"))
    let file = try SafeTensors(contentsOf: folder)
    tensors = file.names.map { TensorDescription(name: $0, type: file[$0]!.dtype.rawValue, shape: file[$0]!.shape) }
  } else {
    let model = try await hub.list(source, revision: revision)
    config = try await hub.contents(of: "config.json", in: model)
    for file in model.files where file.name.hasSuffix(".safetensors") {
      tensors += try await hub.tensors(of: file.name, in: model)
    }
    total = model.bytes
    print("\(source) at \(model.commit.prefix(12)): \(model.files.count) files to download, \(megabytes(total))")
    let here = try hub.cached(source)
    print(here == nil ? "not downloaded" : "downloaded, in \(try hub.folder(for: source).path)")
  }
  let parameters = tensors.reduce(0) { $0 + $1.shape.reduce(1, *) }
  let types = Set(tensors.map(\.type)).sorted().joined(separator: ", ")
  print("\(tensors.count) tensors, \(parameters) parameters, stored as \(types)")
  print("weights in memory: about \(megabytes(Int64(parameters) * 2)) as Float16, \(megabytes(Int64(parameters) * 4)) as Float")
  do {
    let c = try ModelConfiguration(data: config)
    print(
      "supported: yes. \(c.layers) layers, \(c.hiddenSize) wide, \(c.heads) heads (\(c.keyHeads) for keys), "
        + "feed-forward \(c.intermediateSize), vocabulary \(c.vocabularySize), context \(c.contextLength)")
  } catch {
    print("supported: no. \(error)")
  }
  if showTensors {
    for t in tensors.sorted(by: { $0.name.localizedStandardCompare($1.name) == .orderedAscending }) {
      print("  \(t.name) \(t.type) \(t.shape)")
    }
  }
}

do {
  let gguf = try ggufFile()
  if command == "inspect" {
    if let gguf { try inspect(gguf: gguf) } else { try await inspect() }
    exit(0)
  }
  if gguf != nil && command == "pull" { fail("only models on the Hub can be pulled") }
  let folder = try await gguf == nil ? fetched() : URL(fileURLWithPath: "/")
  if command == "pull" {
    print(folder.path)
    exit(0)
  }
  let clock = ContinuousClock()
  var loaded: (any TextGenerator)!
  let loading = try clock.measure {
    if let gguf {
      loaded = try GGUFLanguageModel(contentsOf: gguf)
    } else {
      loaded = try LanguageModel(directory: folder)
    }
  }
  let model = loaded!
  guard let tokenizer = model.tokenizer else { fail(LanguageModelError.noTokenizer.description) }
  if stats { print("loaded in \(String(format: "%.1f", seconds(loading))) s") }

  var history: [ChatMessage] = system.map { [.system($0)] } ?? []
  var seed = UInt64(Date().timeIntervalSince1970)
  func answer(_ text: String) throws {
    history.append(.user(text))
    let prompt = try tokenizer.encode(tokenizer.chatText(history))
    var decoder = StreamingDecoder(tokenizer)
    var reply = ""
    var count = 0
    let start = clock.now
    var first = start
    func emit(_ piece: String) {
      reply += piece
      print(piece, terminator: "")
      fflush(stdout)
    }
    seed &+= 1
    _ = try model.generate(
      tokens: prompt, maxTokens: maxTokens,
      sampler: Sampler(temperature: temperature, topP: 0.9), seed: seed, repetitionPenalty: penalty
    ) { token in
      if count == 0 { first = clock.now }
      count += 1
      emit(decoder.add(token))
      return true
    }
    emit(decoder.finish())
    print()
    history.append(.assistant(reply))
    if stats && count > 0 {
      let after = seconds(clock.now - first)
      print(
        "prompt \(prompt.count) tokens, first reply token after \(String(format: "%.2f", seconds(first - start))) s, "
          + "\(count) tokens at \(Int(Double(count - 1) / max(after, 1e-9)))/s, peak memory \(peakMegabytes()) MB")
    }
  }

  if !question.isEmpty {
    try answer(question)
  } else {
    print("Type a message. An empty line or Ctrl-D ends.")
    while true {
      print("> ", terminator: "")
      fflush(stdout)
      guard let line = readLine(), !line.isEmpty else { break }
      do { try answer(line) } catch LanguageModelError.tooLong(let limit) {
        print("The conversation is longer than the model's \(limit) tokens, so it starts again.")
        history = system.map { [.system($0)] } ?? []
      }
    }
  }
} catch {
  fail("\(error)")
}
