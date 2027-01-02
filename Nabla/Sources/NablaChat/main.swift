import Foundation
import Nabla

// Talk to a published Llama or Qwen2 style model.
//
//   scripts/swiftw run -c release NablaChat <model folder> [question] [--temperature 0.7]
//       [--max-tokens 256] [--repetition-penalty 1.1] [--system "..."] [--stats]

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
let stats = arguments.contains("--stats")
arguments.removeAll { $0 == "--stats" }
guard let folder = arguments.first else {
  fail("usage: NablaChat <model folder> [question] [--temperature t] [--max-tokens n] [--repetition-penalty p] [--system s] [--stats]")
}
let question = arguments.dropFirst().joined(separator: " ")

func peakMegabytes() -> Int {
  var usage = rusage()
  getrusage(RUSAGE_SELF, &usage)
  return usage.ru_maxrss / 1_000_000
}

func seconds(_ duration: Duration) -> Double {
  Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
}

do {
  let clock = ContinuousClock()
  var loaded: LanguageModel!
  let loading = try clock.measure {
    loaded = try LanguageModel(directory: URL(fileURLWithPath: folder))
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
