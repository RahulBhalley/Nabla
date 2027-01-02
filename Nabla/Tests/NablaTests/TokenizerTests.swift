import Foundation
import Nabla
import Testing

/// A tiny tokenizer: every byte, and the merges that spell "hello".
private func tiny(_ change: (inout [String: Any]) -> Void = { _ in }) throws -> Data {
  var vocabulary: [String: Int] = [:]
  var next: UInt32 = 256
  for byte in UInt32(0)..<256 {
    let printable = (33...126).contains(byte) || (161...172).contains(byte)
      || (174...255).contains(byte)
    vocabulary[String(Unicode.Scalar(printable ? byte : next)!)] = Int(byte)
    if !printable { next += 1 }
  }
  for (index, word) in ["he", "ll", "hell", "hello", "Ġhello"].enumerated() {
    vocabulary[word] = 256 + index
  }
  var file: [String: Any] = [
    "model": [
      "type": "BPE", "vocab": vocabulary,
      "merges": ["h e", "l l", "he ll", "hell o", "Ġ hello"],
    ],
    "added_tokens": [["id": 261, "content": "<|end|>", "special": true]],
    "pre_tokenizer": ["type": "ByteLevel", "add_prefix_space": false],
  ]
  change(&file)
  return try JSONSerialization.data(withJSONObject: file)
}

@Suite struct TokenizerTests {
  @Test func encodesAndDecodes() throws {
    let tokenizer = try Tokenizer(data: tiny())
    #expect(tokenizer.count == 262)
    #expect(tokenizer.encode("") == [])
    #expect(tokenizer.encode("hello hello<|end|>") == [259, 260, 261])
    // The second time comes from the cache.
    #expect(tokenizer.encode("hello hello<|end|>") == [259, 260, 261])
    #expect(tokenizer.decode([259, 260, 261]) == "hello hello<|end|>")
    #expect(tokenizer.decode([259, 261, 999, -1], skipSpecialTokens: true) == "hello")
    // Every byte survives a round trip.
    let text = "é 😀\n\t\u{0}中"
    #expect(tokenizer.decode(tokenizer.encode(text)).unicodeScalars.elementsEqual(text.unicodeScalars))
  }

  /// The merges of a very long word finish quickly.
  @Test func longWords() throws {
    let tokenizer = try Tokenizer(data: tiny())
    let ids = tokenizer.encode(String(repeating: "hello", count: 40_000))
    #expect(ids == Array(repeating: 259, count: 40_000))
  }

  @Test func streamsWholeCharacters() throws {
    let tokenizer = try Tokenizer(data: tiny())
    let text = "aé€😀b"
    var decoder = StreamingDecoder(tokenizer)
    let pieces = tokenizer.encode(text).map { decoder.add($0) }
    #expect(pieces.filter { !$0.isEmpty } == ["a", "é", "€", "😀", "b"])
    #expect(decoder.finish() == "")
    // A reply cut off inside a character.
    #expect(decoder.add(tokenizer.encode("€")[0]) == "")
    #expect(decoder.finish() == "\u{FFFD}")
    // Bytes that can never be text are not held back for ever.
    let bad = try #require(tokenizer.id(of: "ÿ"))
    #expect((0..<10).map { _ in decoder.add(bad) }.joined().count + decoder.finish().count == 10)
  }

  @Test func refusesWhatItCannotReproduce() throws {
    let changes: [(inout [String: Any]) -> Void] = [
      { $0["model"] = ["type": "Unigram"] },
      { $0["normalizer"] = ["type": "Lowercase"] },
      { $0["pre_tokenizer"] = ["type": "Whitespace"] },
      { $0["pre_tokenizer"] = nil },
      { $0["post_processor"] = ["type": "TemplateProcessing"] },
      { $0["added_tokens"] = [["id": 261, "content": "x", "lstrip": true]] },
      { $0["added_tokens"] = [["id": -1, "content": "x"]] },
      { $0["truncation"] = ["max_length": 4] },
      { $0["model"] = ["vocab": ["中": 0], "merges": []] },
    ]
    for change in changes {
      #expect(throws: TokenizerError.self) { try Tokenizer(data: tiny(change)) }
    }
    for text in ["", "[]", "{", "{}"] {
      #expect(throws: TokenizerError.self) { try Tokenizer(data: Data(text.utf8)) }
    }
    #expect(throws: TokenizerError.self) { try Tokenizer(data: tiny()).chatText([.user("hi")]) }
  }

  /// NFC as Hugging Face does it, on the cases where Foundation alone would differ.
  @Test func normalizesLikeHuggingFace() throws {
    let tokenizer = try Tokenizer(data: tiny { $0["normalizer"] = ["type": "NFC"] })
    let cases = [
      ("e\u{301}", "\u{E9}"),  // composed
      ("e\u{302}\u{323}", "\u{1EC7}"),  // marks put in order first
      ("\u{1100}\u{1161}\u{11A8}", "\u{AC01}"),  // a Korean syllable
      ("\u{CC6}\u{CC2}\u{CD5}", "\u{CCB}"),  // composed twice over
      ("x\u{F73}\u{334}", "x\u{334}\u{F71}\u{F72}"),  // taken apart and reordered
      ("x\u{345}\u{7FD}", "x\u{345}\u{7FD}"),  // newer than Hugging Face's tables
      ("\u{212B}", "\u{C5}"),  // a character NFC replaces
    ]
    for (input, output) in cases {
      let found = tokenizer.decode(tokenizer.encode(input))
      #expect(found.unicodeScalars.elementsEqual(output.unicodeScalars), "\(input.unicodeScalars.map(\.value))")
    }
  }

  @Test func chatML() throws {
    let config = try JSONSerialization.data(withJSONObject: [
      "eos_token": "<|end|>",
      "chat_template": "{{ '<|im_start|>system\nBe kind.<|im_end|>' }}",
    ])
    let tokenizer = try Tokenizer(data: tiny(), config: config)
    #expect(tokenizer.endOfText == 261)
    #expect(
      try tokenizer.chatText([.user("hi")])
        == "<|im_start|>system\nBe kind.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
    #expect(
      try tokenizer.chatText([.system("S")], addGenerationPrompt: false)
        == "<|im_start|>system\nS<|im_end|>\n")
  }
}

private let fixtures = ProcessInfo.processInfo.environment["NABLA_TOKENIZER_FIXTURES"]

private struct Fixtures: Decodable {
  struct Chat: Decodable {
    let messages: [[String]]
    let prompt: Bool
    let text: String
  }
  struct Model: Decodable {
    let ids: [[Int32]]
    let decoded: [String]
    let odd: [[Int32]]
    let oddDecoded: [String]
    let chats: [Chat]
  }
  let folder: String
  let texts: [String]
  let models: [String: Model]
}

private func same(_ a: String, _ b: String) -> Bool {
  a.unicodeScalars.elementsEqual(b.unicodeScalars)
}

@Suite(.enabled(if: fixtures != nil)) struct TokenizerFixturesTests {
  @Test func matchesHuggingFace() throws {
    let f = try JSONDecoder().decode(
      Fixtures.self, from: Data(contentsOf: URL(fileURLWithPath: fixtures!)))
    let clock = ContinuousClock()
    for (name, model) in f.models.sorted(by: { $0.key < $1.key }) {
      var tokenizer: Tokenizer!
      let loading = try clock.measure {
        tokenizer = try Tokenizer(directory: URL(fileURLWithPath: f.folder).appendingPathComponent(name))
      }
      var ids: [[Int32]] = []
      let encoding = clock.measure { ids = f.texts.map { tokenizer.encode($0) } }
      var wrong = 0
      for (i, text) in f.texts.enumerated() where ids[i] != model.ids[i] {
        wrong += 1
        if wrong <= 5 {
          print("TOK \(name) differs on \(text.unicodeScalars.prefix(40).map { String($0.value, radix: 16) })")
          print("TOK   ours \(ids[i].prefix(20)) theirs \(model.ids[i].prefix(20))")
        }
      }
      let decoding = zip(model.ids, model.decoded).filter { !same(tokenizer.decode($0), $1) }.count
      let odd = zip(model.odd, model.oddDecoded).filter { !same(tokenizer.decode($0), $1) }.count
      for chat in model.chats {
        let text = try tokenizer.chatText(
          chat.messages.map { ChatMessage(role: $0[0], content: $0[1]) },
          addGenerationPrompt: chat.prompt)
        #expect(same(text, chat.text), "\(name) chat")
      }
      let total = model.ids.reduce(0) { $0 + $1.count }
      print("TOK \(name): \(f.texts.count) texts, \(total) ids, \(wrong) differ; \(decoding) + \(odd) decodings differ; \(model.chats.count) chats; load \(loading), encode \(encoding)")
      #expect(wrong == 0 && decoding == 0 && odd == 0)
    }
  }
}
