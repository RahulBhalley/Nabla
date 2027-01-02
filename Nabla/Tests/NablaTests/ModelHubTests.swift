import CryptoKit
import Foundation
import Nabla
import Testing

/// A Hub that lives in memory, with faults to order.
private final class FakeHub: URLProtocol, @unchecked Sendable {
  struct State {
    var files: [String: Data] = [:]
    var commit = "c1"
    /// Sent to a second host, as the Hub does with large files.
    var redirected: Set<String> = []
    /// Cuts this file off after so many bytes, once.
    var cut: [String: Int] = [:]
    /// Sends other bytes of the right length.
    var corrupt: Set<String> = []
    var ignoresRanges = false
    var status: Int?
    var listing: Data?
    var offline = false
    var requests: [(url: URL, authorization: String?, range: String?)] = []
  }
  private static let lock = NSLock()
  nonisolated(unsafe) private static var state = State()
  static func update<R>(_ body: (inout State) -> R) -> R { lock.withLock { body(&state) } }

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func stopLoading() {}

  private static func hash(_ data: Data, large: Bool) -> String {
    func hex(_ bytes: some Sequence<UInt8>) -> String {
      bytes.map { String(format: "%02x", $0) }.joined()
    }
    if large { return hex(SHA256.hash(data: data)) }
    return hex(Insecure.SHA1.hash(data: Data("blob \(data.count)\0".utf8) + data))
  }

  private func answer(_ status: Int, _ body: Data, cut: Bool = false) {
    let response = HTTPURLResponse(
      url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: [:])!
    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client?.urlProtocol(self, didLoad: body)
    if cut {
      // A real connection delivers what it has before it drops.
      Thread.sleep(forTimeInterval: 0.3)
      client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
    } else {
      client?.urlProtocolDidFinishLoading(self)
    }
  }

  override func startLoading() {
    let url = request.url!
    let range = request.value(forHTTPHeaderField: "Range")
    var state = Self.update {
      $0.requests.append((url, request.value(forHTTPHeaderField: "Authorization"), range))
      return $0
    }
    if state.offline {
      client?.urlProtocol(self, didFailWithError: URLError(.notConnectedToInternet))
      return
    }
    if let status = state.status { return answer(status, Data()) }
    let path = url.path
    if path.hasPrefix("/api/") {
      if let listing = state.listing { return answer(200, listing) }
      let siblings = state.files.map { name, data -> [String: Any] in
        let large = name.hasSuffix(".safetensors")
        var file: [String: Any] = ["rfilename": name, "size": data.count]
        if large {
          file["lfs"] = ["sha256": Self.hash(data, large: true)]
        } else {
          file["blobId"] = Self.hash(data, large: false)
        }
        return file
      }
      let body = try! JSONSerialization.data(
        withJSONObject: ["sha": state.commit, "siblings": siblings])
      return answer(200, body)
    }
    let name = url.lastPathComponent
    if state.redirected.contains(name) && url.host != "cdn.example" {
      var next = request
      next.url = URL(string: "https://cdn.example/files/\(name)")!
      let response = HTTPURLResponse(
        url: url, statusCode: 302, httpVersion: "HTTP/1.1",
        headerFields: ["Location": next.url!.absoluteString])!
      client?.urlProtocol(self, wasRedirectedTo: next, redirectResponse: response)
      client?.urlProtocol(self, didFailWithError: URLError(.cancelled))
      return
    }
    guard var body = state.files[name] else { return answer(404, Data()) }
    if state.corrupt.contains(name) { body = Data(body.map { $0 ^ 1 }) }
    var status = 200
    if let range, !state.ignoresRanges {
      let bounds = range.dropFirst(6).split(separator: "-", omittingEmptySubsequences: false)
      let start = Int(bounds[0])!
      let end = Int(bounds[1]).map { min($0 + 1, body.count) } ?? body.count
      body = Data(body[start..<end])
      status = 206
    }
    if let length = state.cut[name] {
      state.cut[name] = nil
      Self.update { $0.cut[name] = nil }
      return answer(status, Data(body.prefix(length)), cut: true)
    }
    answer(status, body)
  }
}

private let weights = Data((0..<3_000_000).map { UInt8(truncatingIfNeeded: $0 &* 7) })
private let small = Data(#"{"model_type": "llama"}"#.utf8)

/// A fresh fake Hub holding one model, and an empty cache.
private func setUp(
  _ change: (inout FakeHub.State) -> Void = { _ in }
) -> (ModelHub, URL) {
  FakeHub.update {
    $0 = FakeHub.State()
    $0.files = [
      "config.json": small, "tokenizer.json": Data("{}".utf8), "model.safetensors": weights,
      // Never wanted.
      "pytorch_model.bin": Data("pickle".utf8), "README.md": Data("x".utf8),
    ]
    change(&$0)
  }
  let cache = FileManager.default.temporaryDirectory
    .appendingPathComponent("nabla-hub-\(UUID().uuidString)")
  let hub = ModelHub(cache: cache, token: "secret") {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [FakeHub.self]
    return configuration
  }
  return (hub, cache)
}

private func requests() -> [(url: URL, authorization: String?, range: String?)] {
  FakeHub.update { $0.requests }
}

private func contents(_ folder: URL) throws -> [String] {
  try FileManager.default.contentsOfDirectory(atPath: folder.path).sorted()
}

private final class Log: @unchecked Sendable {
  let lock = NSLock()
  var values: [(Int64, Int64)] = []
  func add(_ a: Int64, _ b: Int64) { lock.withLock { values.append((a, b)) } }
}

// The fake server is shared, so these run one at a time.
@Suite(.serialized) struct ModelHubTests {
  @Test func downloadsWhatItNeedsOnce() async throws {
    let (hub, cache) = setUp()
    defer { try? FileManager.default.removeItem(at: cache) }
    #expect(try hub.cached("owner/name") == nil)
    let log = Log()
    let folder = try await hub.download("owner/name") { log.add($0, $1) }
    #expect(
      try contents(folder) == [
        ".lock", ".nabla.json", "config.json", "model.safetensors", "tokenizer.json",
      ])
    #expect(try Data(contentsOf: folder.appendingPathComponent("model.safetensors")) == weights)
    let total = Int64(weights.count + small.count + 2)
    #expect(log.values.last! == (total, total))
    #expect(zip(log.values, log.values.dropFirst()).allSatisfy { $0.0 <= $1.0 })
    #expect(requests().allSatisfy { $0.authorization == "Bearer secret" })
    #expect(try hub.cached("owner/name")?.commit == "c1")

    // Again, with no network at all.
    FakeHub.update { $0.offline = true; $0.requests = [] }
    #expect(try await hub.download("owner/name") == folder)
    #expect(try await hub.download("owner/name", revision: "c1") == folder)
    #expect(requests().isEmpty)
    await #expect(throws: (any Error).self) { try await hub.download("owner/name", update: true) }
    // The failed question leaves the model as it was.
    #expect(try hub.cached("owner/name") != nil)
  }

  @Test func resumesAnInterruptedFile() async throws {
    let (hub, cache) = setUp { $0.cut = ["model.safetensors": 1_000_000] }
    defer { try? FileManager.default.removeItem(at: cache) }
    await #expect(throws: (any Error).self) { try await hub.download("owner/name") }
    #expect(try hub.cached("owner/name") == nil)
    let folder = try hub.folder(for: "owner/name")
    #expect(try contents(folder).contains { $0.hasSuffix(".partial") })

    FakeHub.update { $0.requests = [] }
    try await hub.download("owner/name")
    let ranges = requests().compactMap(\.range)
    #expect(ranges == ["bytes=1000000-"])
    // The small files that had arrived are not asked for again.
    #expect(requests().count == 2 || requests().count == 3)
    #expect(try Data(contentsOf: folder.appendingPathComponent("model.safetensors")) == weights)
    #expect(!(try contents(folder).contains { $0.hasSuffix(".partial") }))
  }

  @Test func startsAgainWhenTheRangeIsIgnored() async throws {
    let (hub, cache) = setUp { $0.cut = ["model.safetensors": 1_000_000] }
    defer { try? FileManager.default.removeItem(at: cache) }
    await #expect(throws: (any Error).self) { try await hub.download("owner/name") }
    FakeHub.update { $0.ignoresRanges = true }
    let folder = try await hub.download("owner/name")
    #expect(try Data(contentsOf: folder.appendingPathComponent("model.safetensors")) == weights)
  }

  @Test func refusesWrongContent() async throws {
    let (hub, cache) = setUp { $0.corrupt = ["model.safetensors"] }
    defer { try? FileManager.default.removeItem(at: cache) }
    await #expect(throws: ModelHubError.wrongContent("model.safetensors")) {
      try await hub.download("owner/name")
    }
    let folder = try hub.folder(for: "owner/name")
    #expect(try !contents(folder).contains { $0.contains("safetensors") })
    #expect(try hub.cached("owner/name") == nil)
    // A damaged file in the cache is found and fetched again.
    FakeHub.update { $0.corrupt = [] }
    try await hub.download("owner/name")
    let file = folder.appendingPathComponent("model.safetensors")
    try Data(weights.reversed()).write(to: file)
    FakeHub.update { $0.requests = [] }
    try await hub.download("owner/name", update: true)
    #expect(try Data(contentsOf: file) == weights)
    #expect(requests().count == 2)
  }

  /// Large files come from another host, which must not be given the token.
  @Test func keepsTheTokenToItself() async throws {
    let (hub, cache) = setUp { $0.redirected = ["model.safetensors"] }
    defer { try? FileManager.default.removeItem(at: cache) }
    try await hub.download("owner/name")
    let elsewhere = requests().filter { $0.url.host == "cdn.example" }
    #expect(elsewhere.count == 1)
    #expect(elsewhere.allSatisfy { $0.authorization == nil })
  }

  @Test func updatesToANewCommit() async throws {
    let (hub, cache) = setUp()
    defer { try? FileManager.default.removeItem(at: cache) }
    let folder = try await hub.download("owner/name")
    // The new version is in two parts.
    let index = Data("{}".utf8)
    FakeHub.update {
      $0.commit = "c2"
      $0.files["model.safetensors"] = nil
      $0.files["model.safetensors.index.json"] = index
      $0.files["model-00001-of-00002.safetensors"] = Data("one".utf8)
      $0.files["model-00002-of-00002.safetensors"] = Data("two".utf8)
      $0.requests = []
    }
    try await hub.download("owner/name")
    #expect(requests().isEmpty)
    try await hub.download("owner/name", update: true)
    #expect(try hub.cached("owner/name")?.commit == "c2")
    let names = try contents(folder)
    #expect(!names.contains("model.safetensors"))
    #expect(names.filter { $0.hasSuffix(".safetensors") }.count == 2)
    // config.json and tokenizer.json had not changed.
    #expect(!requests().contains { $0.url.lastPathComponent == "config.json" })
  }

  @Test func reportsWhatTheServerSays() async throws {
    let cases: [(Int, ModelHubError)] = [
      (401, .notFound("owner/name")), (404, .notFound("owner/name")),
      (403, .refused("owner/name")), (500, .server(500, "huggingface.co")),
    ]
    for (status, error) in cases {
      let (hub, cache) = setUp { $0.status = status }
      defer { try? FileManager.default.removeItem(at: cache) }
      await #expect(throws: error) { try await hub.download("owner/name") }
    }
  }

  @Test func refusesBadNamesAndListings() async throws {
    let (hub, cache) = setUp()
    defer { try? FileManager.default.removeItem(at: cache) }
    for name in ["", "name", "a/b/c", "../x", "a/..", "a/.", "/a", "a/", "a b/c", "a/b?x", "é/x"] {
      await #expect(throws: ModelHubError.badName(name)) { try await hub.download(name) }
    }
    for revision in ["..", "a/../b", "", "x?y"] {
      await #expect(throws: ModelHubError.badName(revision)) {
        try await hub.download("owner/name", revision: revision)
      }
    }
    #expect(requests().isEmpty)
    let hash = String(repeating: "a", count: 40)
    let listings = [
      "no",
      #"{"sha": "../x", "siblings": []}"#,
      #"{"sha": "c", "siblings": [{"rfilename": "model.safetensors"}]}"#,
      #"{"sha": "c", "siblings": [{"rfilename": "model.safetensors", "size": -1, "blobId": "\#(hash)"}]}"#,
      #"{"sha": "c", "siblings": [{"rfilename": "model.safetensors", "size": 1, "blobId": "\#(hash)"}]}"#,
    ]
    for listing in listings {
      FakeHub.update { $0.listing = Data(listing.utf8) }
      await #expect(throws: ModelHubError.self) { try await hub.download("owner/name") }
    }
    let (pickled, other) = setUp { $0.files["model.safetensors"] = nil }
    defer { try? FileManager.default.removeItem(at: other) }
    await #expect(throws: ModelHubError.noWeights("owner/name")) {
      try await pickled.download("owner/name")
    }
  }

  @Test func readsTensorHeadersWithoutTheWeights() async throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    try SafeTensors.write(
      ["w": SafeTensor(Tensor<Float>(shape: [300, 200], values: Array(repeating: 1, count: 60000)))],
      to: file)
    let bytes = try Data(contentsOf: file)
    let (hub, cache) = setUp { $0.files["model.safetensors"] = bytes }
    defer { try? FileManager.default.removeItem(at: cache) }
    let model = try await hub.list("owner/name")
    #expect(model.bytes == Int64(bytes.count + small.count + 2))
    let tensors = try await hub.tensors(of: "model.safetensors", in: model)
    #expect(tensors == [TensorDescription(name: "w", type: "F32", shape: [300, 200])])
    #expect(requests().compactMap(\.range).count == 2)
    #expect(try await hub.contents(of: "config.json", in: model) == small)
    // A server that ignores the range would send everything.
    FakeHub.update { $0.ignoresRanges = true }
    await #expect(throws: ModelHubError.self) {
      try await hub.tensors(of: "model.safetensors", in: model)
    }
  }

  @Test func twoDownloadsAtOnce() async throws {
    let (hub, cache) = setUp()
    defer { try? FileManager.default.removeItem(at: cache) }
    async let a = hub.download("owner/name")
    async let b = hub.download("owner/name")
    let folders = try await [a, b]
    #expect(folders[0] == folders[1])
    #expect(try hub.cached("owner/name") != nil)
    #expect(requests().filter { $0.url.lastPathComponent == "model.safetensors" }.count == 1)
  }

  @Test func loadsAModelByName() async throws {
    let local = try tinyFolder()
    defer { try? FileManager.default.removeItem(at: local) }
    let files = try ["config.json", "model.safetensors"].map {
      ($0, try Data(contentsOf: local.appendingPathComponent($0)))
    }
    let (hub, cache) = setUp { $0.files = Dictionary(uniqueKeysWithValues: files) }
    defer { try? FileManager.default.removeItem(at: cache) }
    let model = try await CausalLanguageModel<Float>.load("owner/name", hub: hub)
    let ids = try model.generate(tokens: [1, 2], maxTokens: 4)
    #expect(ids == (try CausalLanguageModel<Float>(directory: local).generate(tokens: [1, 2], maxTokens: 4)))
  }

  @Test func canBeCancelled() async throws {
    let (hub, cache) = setUp()
    defer { try? FileManager.default.removeItem(at: cache) }
    let task = Task { try await hub.download("owner/name") }
    task.cancel()
    await #expect(throws: (any Error).self) { try await task.value }
    try await hub.download("owner/name")
    #expect(try hub.cached("owner/name") != nil)
  }
}
