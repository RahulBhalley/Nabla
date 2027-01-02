import Foundation

// Byte-level byte pair encoding, as Hugging Face's `tokenizers` does it, read from a model's
// `tokenizer.json`. Anything in the file that we do not reproduce is refused, not ignored, since
// a tokenizer that is nearly right gives a model nearly the right text.

public enum TokenizerError: Error, CustomStringConvertible, Equatable {
  case damaged(String)
  case unsupported(String)

  public var description: String {
    switch self {
    case .damaged(let why): return "damaged tokenizer file: \(why)"
    case .unsupported(let what): return "this tokenizer uses \(what), which is not supported"
    }
  }
}

/// One message of a conversation.
public struct ChatMessage: Sendable, Equatable {
  public var role: String
  public var content: String
  public init(role: String, content: String) {
    (self.role, self.content) = (role, content)
  }
  public static func system(_ content: String) -> ChatMessage { .init(role: "system", content: content) }
  public static func user(_ content: String) -> ChatMessage { .init(role: "user", content: content) }
  public static func assistant(_ content: String) -> ChatMessage {
    .init(role: "assistant", content: content)
  }
}

/// A step that cuts text into the pieces that are encoded on their own.
private enum Splitter: @unchecked Sendable {
  /// Every match and every gap between matches is a piece. `NSRegularExpression` is immutable.
  case pattern(NSRegularExpression)
  /// Each numeric character is a piece.
  case digits

  func split(_ pieces: [String]) -> [String] {
    var result: [String] = []
    for piece in pieces {
      switch self {
      case .pattern(let regex):
        let text = piece as NSString
        var end = 0
        regex.enumerateMatches(in: piece, range: NSRange(location: 0, length: text.length)) {
          match, _, _ in
          guard let range = match?.range, range.length > 0 else { return }
          if range.location > end {
            result.append(text.substring(with: NSRange(location: end, length: range.location - end)))
          }
          result.append(text.substring(with: range))
          end = range.location + range.length
        }
        if end < text.length { result.append(text.substring(from: end)) }
      case .digits:
        var run = String.UnicodeScalarView()
        for scalar in piece.unicodeScalars {
          switch scalar.properties.generalCategory {
          case .decimalNumber, .letterNumber, .otherNumber:
            if !run.isEmpty { result.append(String(run)) }
            run = .init()
            result.append(String(scalar))
          default: run.append(scalar)
          }
        }
        if !run.isEmpty { result.append(String(run)) }
      }
    }
    return result
  }
}

/// GPT-2's pattern, which `ByteLevel` uses when asked to split.
private let byteLevelPattern =
  #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#

private func splitter(_ pattern: String) throws -> Splitter {
  // The patterns are written for Oniguruma, whose \s is Unicode's white space. ICU's is not.
  let pattern = pattern.replacingOccurrences(of: #"\s"#, with: #"\p{White_Space}"#)
    .replacingOccurrences(of: #"\S"#, with: #"\P{White_Space}"#)
  do { return .pattern(try NSRegularExpression(pattern: pattern)) } catch {
    throw TokenizerError.unsupported("the pattern \(pattern)")
  }
}

/// NFC as Hugging Face's `tokenizers` does it: its tables are those of Unicode 9, so a newer
/// character is left alone and nothing is reordered across it.
///
/// Foundation's own NFC uses newer tables, and does not always reorder what a decomposition
/// leaves behind, so only its decomposition is used, and the rest is done here.
private func composed(_ text: String) -> String {
  // Below the combining marks there is nothing to reorder.
  if text.unicodeScalars.allSatisfy({ $0.value < 0x300 }) {
    return text.precomposedStringWithCanonicalMapping
  }
  var result = String.UnicodeScalarView()
  var run = String.UnicodeScalarView()
  for scalar in text.unicodeScalars {
    if (scalar.properties.age?.major ?? 0) >= 10 {
      result.append(contentsOf: recomposed(run))
      result.append(scalar)
      run = .init()
    } else {
      run.append(scalar)
    }
  }
  result.append(contentsOf: recomposed(run))
  return String(result)
}

/// The canonical composition of Unicode's annex 15.
private func recomposed(_ run: String.UnicodeScalarView) -> [Unicode.Scalar] {
  var scalars = Array(String(run).decomposedStringWithCanonicalMapping.unicodeScalars)
  func order(_ scalar: Unicode.Scalar) -> UInt8 { scalar.properties.canonicalCombiningClass.rawValue }
  // Marks are sorted by class, keeping the order of equals.
  var start = 0
  while start < scalars.count {
    var end = start
    while end < scalars.count && order(scalars[end]) != 0 { end += 1 }
    if end - start > 1 {
      scalars[start..<end] = ArraySlice(
        scalars[start..<end].enumerated()
          .sorted { (order($0.element), $0.offset) < (order($1.element), $1.offset) }
          .map(\.element))
    }
    start = end + 1
  }
  var result: [Unicode.Scalar] = []
  var starter: Int?
  var last: UInt8 = 0
  for scalar in scalars {
    let mine = order(scalar)
    // A mark joins its starter unless one of the same or a higher class stands between.
    if let starter, starter == result.count - 1 || (last != 0 && last < mine) {
      if let joined = composite(result[starter], scalar) {
        result[starter] = joined
        continue
      }
    }
    if mine == 0 { starter = result.count }
    last = mine
    result.append(scalar)
  }
  return result
}

/// The one character that `first` followed by `second` makes, if there is one.
private func composite(_ first: Unicode.Scalar, _ second: Unicode.Scalar) -> Unicode.Scalar? {
  let (a, b) = (first.value, second.value)
  // Korean syllables are computed: a leading and a vowel letter, then perhaps a trailing one.
  if (0x1100...0x1112).contains(a) && (0x1161...0x1175).contains(b) {
    return Unicode.Scalar(0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28)
  }
  if (0xAC00...0xD7A3).contains(a) && (a - 0xAC00) % 28 == 0 && (0x11A8...0x11C2).contains(b) {
    return Unicode.Scalar(a + b - 0x11A7)
  }
  return composites[UInt64(a) << 32 | UInt64(b)]
}

/// Every other pair that composes, gathered once, the first time such a text is seen.
private let composites: [UInt64: Unicode.Scalar] = {
  var table: [UInt64: Unicode.Scalar] = [:]
  for value in UInt32(0xC0)..<0x30000 where !(0xAC00...0xD7A3).contains(value) {
    guard let scalar = Unicode.Scalar(value), (scalar.properties.age?.major ?? 99) < 10 else {
      continue
    }
    let whole = String(scalar)
    var parts = whole.decomposedStringWithCanonicalMapping.unicodeScalars
    // Characters that NFC itself takes apart are never put together.
    guard parts.count > 1,
      whole.precomposedStringWithCanonicalMapping.unicodeScalars.elementsEqual([scalar])
    else { continue }
    let second = parts.removeLast()
    let first = String(parts).precomposedStringWithCanonicalMapping.unicodeScalars
    if first.count == 1 {
      table[UInt64(first.first!.value) << 32 | UInt64(second.value)] = scalar
    }
  }
  return table
}()

/// GPT-2 writes each byte as a printable character, so that the vocabulary is text.
private let byteCharacters: [Unicode.Scalar] = {
  var result: [Unicode.Scalar] = []
  var next: UInt32 = 256
  for byte in UInt32(0)..<256 {
    let printable = (33...126).contains(byte) || (161...172).contains(byte)
      || (174...255).contains(byte)
    result.append(Unicode.Scalar(printable ? byte : next)!)
    if !printable { next += 1 }
  }
  return result
}()

private let characterBytes: [Unicode.Scalar: UInt8] = Dictionary(
  uniqueKeysWithValues: byteCharacters.enumerated().map { ($1, UInt8($0)) })

private struct AddedToken: Sendable {
  let id: Int32
  let bytes: [UInt8]
  let special: Bool
}

/// Turns text into the ids a model reads, and back.
public struct Tokenizer: Sendable {
  private let vocabulary: [String: Int32]
  /// The bytes each id stands for.
  private let tokenBytes: [Int32: [UInt8]]
  private let byteIDs: [Int32]
  /// The rank and result of joining two tokens, keyed by both ids.
  private let merges: [UInt64: (rank: Int32, id: Int32)]
  private let composes: Bool
  private let splitters: [Splitter]
  private let addsPrefixSpace: Bool
  private let added: [Int32: AddedToken]
  /// Added tokens matched in the text as given, and after normalization.
  private let rawTokens: [AddedToken]
  private let normalizedTokens: [AddedToken]
  private let cache = PieceCache()

  /// The token that ends a reply, and the one that starts a text, if the model has them.
  public private(set) var endOfText: Int32?
  public private(set) var startOfText: Int32?
  private var chat: (defaultSystem: String?, present: Bool) = (nil, false)

  /// One more than the largest id.
  public var count: Int { Int((tokenBytes.keys.max() ?? -1) + 1) }

  /// The id of a token written as the vocabulary writes it, such as `<|im_end|>`.
  public func id(of token: String) -> Int32? { vocabulary[token] }

  /// Reads `tokenizer.json`, and `tokenizer_config.json` if it is beside it.
  public init(directory: URL) throws {
    let config = directory.appendingPathComponent("tokenizer_config.json")
    try self.init(
      data: Data(contentsOf: directory.appendingPathComponent("tokenizer.json")),
      config: FileManager.default.fileExists(atPath: config.path)
        ? Data(contentsOf: config) : nil)
  }

  public init(data: Data, config: Data? = nil) throws {
    func object(_ data: Data) throws -> [String: Any] {
      guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        throw TokenizerError.damaged("not a JSON object")
      }
      return object
    }
    let file = try object(data)
    guard let model = file["model"] as? [String: Any],
      let words = model["vocab"] as? [String: Int],
      let pairs = model["merges"] as? [Any]
    else { throw TokenizerError.unsupported("a model other than byte pair encoding") }
    if let type = model["type"] as? String, type != "BPE" {
      throw TokenizerError.unsupported("a \(type) model")
    }
    for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
      if let value = model[key] as? String, !value.isEmpty {
        throw TokenizerError.unsupported(key)
      }
    }
    for key in ["byte_fallback", "fuse_unk", "ignore_merges"] where model[key] as? Bool == true {
      throw TokenizerError.unsupported(key)
    }
    if model["dropout"] is NSNumber { throw TokenizerError.unsupported("merge dropout") }
    for key in ["truncation", "padding"] where file[key] is [String: Any] {
      throw TokenizerError.unsupported(key)
    }

    var vocabulary: [String: Int32] = [:]
    var tokenBytes: [Int32: [UInt8]] = [:]
    for (word, id) in words {
      guard let id = Int32(exactly: id), id >= 0 else {
        throw TokenizerError.damaged("an id out of range")
      }
      let bytes = word.unicodeScalars.compactMap { characterBytes[$0] }
      guard bytes.count == word.unicodeScalars.count else {
        throw TokenizerError.unsupported("a vocabulary that is not byte level")
      }
      vocabulary[word] = id
      tokenBytes[id] = bytes
    }
    // Some vocabularies leave out bytes, which are then dropped, as Hugging Face drops them.
    byteIDs = byteCharacters.map { vocabulary[String($0)] ?? -1 }

    var merges: [UInt64: (rank: Int32, id: Int32)] = [:]
    for (rank, pair) in pairs.enumerated() {
      // Older files write "a b", newer ones ["a", "b"].
      let parts =
        (pair as? [String])
        ?? (pair as? String)?.unicodeScalars.split(separator: " ", omittingEmptySubsequences: false)
        .map { String($0) }
      guard let parts, parts.count == 2, let rank = Int32(exactly: rank) else {
        throw TokenizerError.damaged("merge \(rank) is not a pair")
      }
      // A merge whose parts or result are not tokens can never happen.
      guard let first = vocabulary[parts[0]], let second = vocabulary[parts[1]],
        let joined = vocabulary[parts[0] + parts[1]]
      else { continue }
      merges[pairKey(first, second)] = (rank, joined)
    }
    self.merges = merges

    var added: [Int32: AddedToken] = [:]
    var raw: [AddedToken] = []
    var normalized: [AddedToken] = []
    for entry in file["added_tokens"] as? [[String: Any]] ?? [] {
      guard let number = entry["id"] as? Int, let id = Int32(exactly: number), id >= 0,
        let content = entry["content"] as? String, !content.isEmpty
      else { throw TokenizerError.damaged("an added token without an id or text") }
      for key in ["single_word", "lstrip", "rstrip"] where entry[key] as? Bool == true {
        throw TokenizerError.unsupported("an added token with \(key)")
      }
      let token = AddedToken(
        id: id, bytes: Array(content.utf8), special: entry["special"] as? Bool ?? false)
      added[id] = token
      vocabulary[content] = id
      tokenBytes[id] = token.bytes
      if entry["normalized"] as? Bool == true { normalized.append(token) } else { raw.append(token) }
    }
    self.added = added
    rawTokens = raw
    normalizedTokens = normalized
    self.vocabulary = vocabulary
    self.tokenBytes = tokenBytes

    switch (file["normalizer"] as? [String: Any])?["type"] as? String {
    case nil: composes = false
    case "NFC": composes = true
    case let other?: throw TokenizerError.unsupported("the \(other) normalizer")
    }

    var splitters: [Splitter] = []
    var prefixSpace = false
    var byteLevel = false
    func add(_ step: [String: Any]) throws {
      guard !byteLevel else { throw TokenizerError.unsupported("a step after ByteLevel") }
      switch step["type"] as? String {
      case "Sequence":
        for inner in step["pretokenizers"] as? [[String: Any]] ?? [] { try add(inner) }
      case "Split":
        guard let regex = (step["pattern"] as? [String: Any])?["Regex"] as? String,
          step["behavior"] as? String == "Isolated", step["invert"] as? Bool != true
        else { throw TokenizerError.unsupported("this kind of Split") }
        splitters.append(try splitter(regex))
      case "Digits":
        guard step["individual_digits"] as? Bool == true else {
          throw TokenizerError.unsupported("grouped digits")
        }
        splitters.append(.digits)
      case "ByteLevel":
        byteLevel = true
        prefixSpace = step["add_prefix_space"] as? Bool ?? true
        // The prefix space belongs before the other steps see the text, which we do only alone.
        if prefixSpace && !splitters.isEmpty {
          throw TokenizerError.unsupported("a prefix space after other steps")
        }
        if step["use_regex"] as? Bool ?? true { splitters.append(try splitter(byteLevelPattern)) }
      case let other:
        throw TokenizerError.unsupported("the \(other ?? "unnamed") pre-tokenizer")
      }
    }
    guard let first = file["pre_tokenizer"] as? [String: Any] else {
      throw TokenizerError.unsupported("no pre-tokenizer")
    }
    try add(first)
    guard byteLevel else { throw TokenizerError.unsupported("no ByteLevel pre-tokenizer") }
    self.splitters = splitters
    addsPrefixSpace = prefixSpace

    if let processor = file["post_processor"] as? [String: Any],
      processor["type"] as? String != "ByteLevel"
    {
      // Such as a template that adds a token at the start.
      throw TokenizerError.unsupported("a \(processor["type"] ?? "unnamed") post-processor")
    }

    let settings = try config.map(object) ?? [:]
    func token(_ key: String) -> Int32? {
      let value = settings[key]
      let text = value as? String ?? (value as? [String: Any])?["content"] as? String
      return text.flatMap { vocabulary[$0] }
    }
    endOfText = token("eos_token") ?? vocabulary["<|endoftext|>"]
    startOfText = token("bos_token")
    if let template = settings["chat_template"] as? String, template.contains("<|im_start|>") {
      // The system message the template adds when a conversation has none.
      let pattern = #"<\|im_start\|>system(?:\n|\\n)([^{}'<]+)<\|im_end\|>"#
      let text = template as NSString
      let match = try NSRegularExpression(pattern: pattern).firstMatch(
        in: template, range: NSRange(location: 0, length: text.length))
      chat = (match.map { text.substring(with: $0.range(at: 1)) }, true)
    }
  }

  // MARK: - Encoding

  public func encode(_ text: String) -> [Int32] {
    var result: [Int32] = []
    for (segment, token) in divide(text[...].utf8, by: rawTokens) {
      if let token {
        result.append(token)
        continue
      }
      var segment = String(decoding: segment, as: UTF8.self)
      if composes { segment = composed(segment) }
      for (part, token) in divide(segment[...].utf8, by: normalizedTokens) {
        if let token {
          result.append(token)
        } else {
          encodePlain(String(decoding: part, as: UTF8.self), into: &result)
        }
      }
    }
    return result
  }

  /// Cuts out the added tokens: at each place the longest that starts there.
  private func divide(
    _ text: Substring.UTF8View, by tokens: [AddedToken]
  ) -> [(ArraySlice<UInt8>, Int32?)] {
    let bytes = Array(text)
    if tokens.isEmpty { return bytes.isEmpty ? [] : [(bytes[...], nil)] }
    let firsts = Set(tokens.map { $0.bytes[0] })
    var result: [(ArraySlice<UInt8>, Int32?)] = []
    var (start, at) = (0, 0)
    while at < bytes.count {
      if firsts.contains(bytes[at]),
        let token = tokens.filter({ bytes[at...].starts(with: $0.bytes) })
          .max(by: { $0.bytes.count < $1.bytes.count })
      {
        if start < at { result.append((bytes[start..<at], nil)) }
        result.append((bytes[at..<at + token.bytes.count], token.id))
        at += token.bytes.count
        start = at
      } else {
        at += 1
      }
    }
    if start < bytes.count { result.append((bytes[start...], nil)) }
    return result
  }

  private func encodePlain(_ text: String, into result: inout [Int32]) {
    var text = text
    if addsPrefixSpace, let first = text.unicodeScalars.first, !first.properties.isWhitespace {
      text = " " + text
    }
    var pieces = text.isEmpty ? [] : [text]
    for splitter in splitters { pieces = splitter.split(pieces) }
    for piece in pieces {
      let bytes = Array(piece.utf8)
      if let known = cache[bytes] {
        result += known
        continue
      }
      let ids = merge(bytes)
      cache[bytes] = ids
      result += ids
    }
  }

  /// Joins neighbouring tokens, the lowest ranked pair first and the leftmost of equals. A heap
  /// keeps this quick for very long pieces.
  private func merge(_ bytes: [UInt8]) -> [Int32] {
    var ids = bytes.compactMap { byteIDs[Int($0)] < 0 ? nil : byteIDs[Int($0)] }
    let count = ids.count
    if count < 2 { return ids }
    var next = (0..<count).map { $0 + 1 }
    var previous = (0..<count).map { $0 - 1 }
    var heap = Heap()
    func consider(_ left: Int) {
      let right = next[left]
      if right < count, let found = merges[pairKey(ids[left], ids[right])] {
        heap.push(Candidate(rank: found.rank, left: left, first: ids[left], second: ids[right]))
      }
    }
    for i in 0..<count - 1 { consider(i) }
    while let best = heap.pop() {
      let (left, right) = (best.left, next[best.left])
      // A pair that has changed since it was queued is out of date.
      guard ids[left] == best.first, right < count, ids[right] == best.second else { continue }
      ids[left] = merges[pairKey(best.first, best.second)]!.id
      ids[right] = -1
      next[left] = next[right]
      if next[right] < count { previous[next[right]] = left }
      consider(left)
      if previous[left] >= 0 { consider(previous[left]) }
    }
    return ids.filter { $0 >= 0 }
  }

  // MARK: - Decoding

  /// The bytes of `ids`. Ids that stand for nothing are left out.
  fileprivate func bytes(_ ids: some Sequence<Int32>, skipSpecial: Bool) -> [UInt8] {
    var result: [UInt8] = []
    for id in ids {
      if skipSpecial, added[id]?.special == true { continue }
      result += tokenBytes[id] ?? []
    }
    return result
  }

  /// Bytes that are not UTF-8, such as half of a character, become U+FFFD.
  public func decode(_ ids: [Int32], skipSpecialTokens: Bool = false) -> String {
    String(decoding: bytes(ids, skipSpecial: skipSpecialTokens), as: UTF8.self)
  }

  // MARK: - Chat

  /// A conversation in the ChatML form that SmolLM2 and Qwen are trained on. With
  /// `addGenerationPrompt` it ends where the model's reply begins. Tool calls are not covered.
  public func chatText(_ messages: [ChatMessage], addGenerationPrompt: Bool = true) throws -> String {
    guard chat.present else { throw TokenizerError.unsupported("a chat template other than ChatML") }
    var messages = messages
    if messages.first?.role != "system", let system = chat.defaultSystem {
      messages.insert(.system(system), at: 0)
    }
    var text = messages.map { "<|im_start|>\($0.role)\n\($0.content)<|im_end|>\n" }.joined()
    if addGenerationPrompt { text += "<|im_start|>assistant\n" }
    return text
  }
}

private func pairKey(_ first: Int32, _ second: Int32) -> UInt64 {
  UInt64(UInt32(bitPattern: first)) << 32 | UInt64(UInt32(bitPattern: second))
}

private struct Candidate {
  let rank: Int32
  let left: Int
  let first: Int32
  let second: Int32
  func precedes(_ other: Candidate) -> Bool {
    rank != other.rank ? rank < other.rank : left < other.left
  }
}

private struct Heap {
  var items: [Candidate] = []

  mutating func push(_ item: Candidate) {
    items.append(item)
    var child = items.count - 1
    while child > 0 && items[child].precedes(items[(child - 1) / 2]) {
      items.swapAt(child, (child - 1) / 2)
      child = (child - 1) / 2
    }
  }

  mutating func pop() -> Candidate? {
    guard !items.isEmpty else { return nil }
    items.swapAt(0, items.count - 1)
    let top = items.removeLast()
    var parent = 0
    while true {
      var least = parent
      for child in [2 * parent + 1, 2 * parent + 2]
      where child < items.count && items[child].precedes(items[least]) {
        least = child
      }
      if least == parent { return top }
      items.swapAt(parent, least)
      parent = least
    }
  }
}

/// Words repeat, so what has been merged is remembered.
private final class PieceCache: @unchecked Sendable {
  private let lock = NSLock()
  private var ids: [[UInt8]: [Int32]] = [:]

  subscript(_ piece: [UInt8]) -> [Int32]? {
    get { lock.withLock { ids[piece] } }
    set {
      lock.withLock {
        if ids.count >= 100_000 { ids = [:] }
        if piece.count <= 64 { ids[piece] = newValue }
      }
    }
  }
}

/// Decodes a reply as it is written, holding back a character until all its bytes are in.
public struct StreamingDecoder: Sendable {
  private let tokenizer: Tokenizer
  private var pending: [UInt8] = []

  public init(_ tokenizer: Tokenizer) { self.tokenizer = tokenizer }

  /// The text that `id` completes, which may be empty.
  public mutating func add(_ id: Int32) -> String {
    pending += tokenizer.bytes([id], skipSpecial: true)
    // Where a last, unfinished character starts: at most three bytes back.
    var keep = 0
    for back in 1...3 where back <= pending.count {
      let byte = pending[pending.count - back]
      if byte & 0xC0 == 0x80 { continue }
      let length = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1
      if length > back { keep = back }
      break
    }
    let text = String(decoding: pending.dropLast(keep), as: UTF8.self)
    pending.removeFirst(pending.count - keep)
    return text
  }

  /// What is left when the reply ends.
  public mutating func finish() -> String {
    defer { pending = [] }
    return String(decoding: pending, as: UTF8.self)
  }
}
