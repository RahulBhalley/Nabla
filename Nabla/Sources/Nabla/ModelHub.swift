import CryptoKit
import Foundation

// Fetching a model from the Hugging Face Hub by its name. Only the files that are read are
// downloaded, each is checked against the size and hash the Hub lists, and a complete model is
// used again without touching the network.

public enum ModelHubError: Error, CustomStringConvertible, Equatable {
  case badName(String)
  case notFound(String)
  case refused(String)
  case server(Int, String)
  case badListing(String)
  case noWeights(String)
  case wrongContent(String)
  case noSpace(needed: Int64, free: Int64)
  case cannotWrite(String)

  public var description: String {
    switch self {
    case .badName(let name): return "\"\(name)\" is not a model name such as owner/name"
    case .notFound(let name):
      return "no model \(name) on the Hub (a private one needs a token in HF_TOKEN)"
    case .refused(let name):
      return "\(name) is gated: accept its terms on the Hub and set HF_TOKEN"
    case .server(let status, let url): return "the server answered \(status) for \(url)"
    case .badListing(let why): return "the Hub's description of the model \(why)"
    case .noWeights(let name): return "\(name) has no safetensors weights"
    case .wrongContent(let file): return "\(file) did not arrive as the Hub describes it"
    case .noSpace(let needed, let free):
      return "the download needs \(needed / 1_000_000) MB and \(free / 1_000_000) MB are free"
    case .cannotWrite(let path): return "cannot write \(path)"
    }
  }
}

/// One file of a model, as the Hub lists it.
public struct HubFile: Codable, Sendable, Equatable {
  public let name: String
  public let size: Int64
  /// SHA-256 for large files, otherwise git's SHA-1 of the blob.
  public let hash: String
}

/// A model at one commit.
public struct HubModel: Codable, Sendable, Equatable {
  public let name: String
  public let commit: String
  /// The files that loading the model needs.
  public let files: [HubFile]
  public var bytes: Int64 { files.reduce(0) { $0 + $1.size } }
}

/// A tensor as a file's header describes it.
public struct TensorDescription: Sendable, Equatable {
  public let name: String
  public let type: String
  public let shape: [Int]
  public init(name: String, type: String, shape: [Int]) {
    (self.name, self.type, self.shape) = (name, type, shape)
  }
}

/// The Hugging Face Hub and the local cache of what came from it.
public struct ModelHub: Sendable {
  /// Bytes in place so far, and bytes in all.
  public typealias Progress = @Sendable (Int64, Int64) -> Void

  public var cache: URL
  public var endpoint: URL
  /// Sent to `endpoint` only, and never written anywhere. Needed for gated and private models.
  public var token: String?
  var configuration: @Sendable () -> URLSessionConfiguration = { .ephemeral }

  public static var defaultCache: URL {
    FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("Nabla/hub")
  }

  public init(
    cache: URL = ModelHub.defaultCache,
    endpoint: URL = URL(string: "https://huggingface.co")!,
    token: String? = ProcessInfo.processInfo.environment["HF_TOKEN"]
  ) {
    (self.cache, self.endpoint) = (cache, endpoint)
    self.token = token?.isEmpty == true ? nil : token
  }

  /// A hub whose requests are answered by `configuration`, for tests.
  public init(
    cache: URL, token: String?, configuration: @escaping @Sendable () -> URLSessionConfiguration
  ) {
    self.init(cache: cache, token: token)
    self.configuration = configuration
  }

  // MARK: - Names and places

  private static func isPlain(_ part: some StringProtocol) -> Bool {
    !part.isEmpty && part != "." && part != ".." && part.count <= 200
      && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "._-".contains($0)) }
  }

  /// Where the model `name` is kept.
  public func folder(for name: String) throws -> URL {
    let parts = name.split(separator: "/", omittingEmptySubsequences: false)
    guard parts.count == 2, parts.allSatisfy(Self.isPlain) else {
      throw ModelHubError.badName(name)
    }
    return cache.appendingPathComponent(String(parts[0]), isDirectory: true)
      .appendingPathComponent(String(parts[1]), isDirectory: true)
  }

  private static let manifestName = ".nabla.json"

  /// The model as it is in the cache, if every file of it is there.
  public func cached(_ name: String) throws -> HubModel? {
    let folder = try folder(for: name)
    guard let data = try? Data(contentsOf: folder.appendingPathComponent(Self.manifestName)),
      let model = try? JSONDecoder().decode(HubModel.self, from: data), !model.files.isEmpty,
      model.files.allSatisfy({
        Self.isPlain($0.name) && size(of: folder.appendingPathComponent($0.name)) == $0.size
      })
    else { return nil }
    return model
  }

  private func size(of file: URL) -> Int64? {
    let values = try? FileManager.default.attributesOfItem(atPath: file.path)
    return (values?[.size] as? NSNumber)?.int64Value
  }

  // MARK: - The listing

  /// What the Hub holds for `name`, and which of it loading needs.
  public func list(_ name: String, revision: String = "main") async throws -> HubModel {
    _ = try folder(for: name)
    guard revision.split(separator: "/", omittingEmptySubsequences: false).allSatisfy(Self.isPlain)
    else { throw ModelHubError.badName(revision) }
    let url = URL(
      string: "api/models/\(name)/revision/\(revision.replacingOccurrences(of: "/", with: "%2F"))?blobs=true",
      relativeTo: endpoint)!
    let data = try await data(url, name: name, limit: 20_000_000)

    struct Listing: Decodable {
      struct File: Decodable {
        struct LFS: Decodable { let sha256: String }
        let rfilename: String
        let size: Int64?
        let blobId: String?
        let lfs: LFS?
      }
      let sha: String
      let siblings: [File]
    }
    guard let listing = try? JSONDecoder().decode(Listing.self, from: data) else {
      throw ModelHubError.badListing("cannot be read")
    }
    guard Self.isPlain(listing.sha) else { throw ModelHubError.badListing("has no commit") }

    // Only files in the top folder, by names we know. Pickled weights are never fetched.
    var wanted = [
      "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    ]
    let names = Set(listing.siblings.map(\.rfilename))
    if names.contains("model.safetensors.index.json") {
      wanted.append("model.safetensors.index.json")
      wanted += names.filter { $0.hasPrefix("model-") && $0.hasSuffix(".safetensors") }.sorted()
    } else if names.contains("model.safetensors") {
      wanted.append("model.safetensors")
    } else {
      throw ModelHubError.noWeights(name)
    }
    let files = try wanted.filter(names.contains).map { wantedName -> HubFile in
      let file = listing.siblings.first { $0.rfilename == wantedName }!
      guard Self.isPlain(wantedName), let size = file.size, size >= 0, size < 1 << 40,
        let hash = file.lfs?.sha256 ?? file.blobId,
        hash.count == (file.lfs == nil ? 40 : 64), hash.allSatisfy(\.isHexDigit)
      else { throw ModelHubError.badListing("lacks the size or hash of \(wantedName)") }
      return HubFile(name: wantedName, size: size, hash: hash.lowercased())
    }
    guard files.contains(where: { $0.name == "config.json" }) else {
      throw ModelHubError.badListing("has no config.json")
    }
    return HubModel(name: name, commit: listing.sha, files: files)
  }

  // MARK: - Looking without downloading

  private func address(_ file: String, in model: HubModel) throws -> URL {
    _ = try folder(for: model.name)
    guard Self.isPlain(file), Self.isPlain(model.commit) else { throw ModelHubError.badName(file) }
    return URL(string: "\(model.name)/resolve/\(model.commit)/\(file)", relativeTo: endpoint)!
  }

  /// A small file of a model, such as its config.json.
  public func contents(of file: String, in model: HubModel) async throws -> Data {
    try await data(address(file, in: model), name: model.name, limit: 20_000_000)
  }

  /// The tensors in a safetensors file, read from its header without the rest.
  public func tensors(of file: String, in model: HubModel) async throws -> [TensorDescription] {
    let url = try address(file, in: model)
    let start = try await data(url, name: model.name, limit: 8, range: 0..<8)
    let length = start.reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
    guard start.count == 8, length > 0, length <= 100_000_000 else {
      throw SafeTensorsError.damaged("the header length is wrong")
    }
    let header = try await data(
      url, name: model.name, limit: Int(length), range: 8..<8 + Int(length))
    guard let entries = try? JSONSerialization.jsonObject(with: header) as? [String: Any] else {
      throw SafeTensorsError.damaged("the header is not a JSON object")
    }
    return try entries.filter { $0.key != "__metadata__" }.map { name, value in
      guard let entry = value as? [String: Any], let type = entry["dtype"] as? String,
        let shape = entry["shape"] as? [Int], shape.count <= 16,
        shape.allSatisfy({ $0 >= 0 && $0 <= 1 << 31 }),
        shape.reduce(1.0, { $0 * Double($1) }) < 1e12
      else { throw SafeTensorsError.damaged("\(name) is described wrongly") }
      return TensorDescription(name: name, type: type, shape: shape)
    }
  }

  // MARK: - Downloading

  /// The folder holding the model `name`, downloading what is missing. A model that is complete
  /// is used as it is, with no network, unless `update` asks the Hub whether it has changed.
  /// An interrupted download continues where it stopped.
  @discardableResult
  public func download(
    _ name: String, revision: String = "main", update: Bool = false,
    progress: @escaping Progress = { _, _ in }
  ) async throws -> URL {
    let folder = try folder(for: name)
    if !update && revision == "main", try cached(name) != nil { return folder }
    // A commit that is already here needs no question.
    if !update, try cached(name)?.commit == revision { return folder }

    let model = try await list(name, revision: revision)
    let manager = FileManager.default
    try manager.createDirectory(at: folder, withIntermediateDirectories: true)
    let lock = try await Lock(folder.appendingPathComponent(".lock"))
    defer { lock.release() }

    // Files already here and right are kept, however they got here.
    var missing: [HubFile] = []
    var done: Int64 = 0
    for file in model.files {
      let url = folder.appendingPathComponent(file.name)
      if size(of: url) == file.size, try matches(url, file) {
        done += file.size
      } else {
        missing.append(file)
      }
    }
    if !missing.isEmpty {
      // Without this, a model half replaced would pass for the old one.
      try? manager.removeItem(at: folder.appendingPathComponent(Self.manifestName))
    }

    func partial(_ file: HubFile) -> URL {
      // Named for the content, so that a changed file never continues an old one.
      folder.appendingPathComponent(".\(file.name).\(file.hash.prefix(16)).partial")
    }
    let needed = missing.reduce(0) { $0 + $1.size - min(size(of: partial($1)) ?? 0, $1.size) }
    let values = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
    if let free = values?.volumeAvailableCapacityForImportantUsage, free > 0,
      needed + 100_000_000 > free, needed > 0
    {
      throw ModelHubError.noSpace(needed: needed, free: free)
    }

    for file in missing {
      let temporary = partial(file)
      let url = URL(string: "\(name)/resolve/\(model.commit)/\(file.name)", relativeTo: endpoint)!
      var have = size(of: temporary) ?? 0
      if have > file.size {
        try manager.removeItem(at: temporary)
        have = 0
      }
      // A transfer reports its own last byte.
      let transfers = have < file.size || size(of: temporary) == nil
      if transfers {
        let before = done
        try await fetch(url, name: name, into: temporary, from: have, size: file.size) {
          progress(before + $0, model.bytes)
        }
      }
      guard size(of: temporary) == file.size, try matches(temporary, file) else {
        // Keep an unfinished file for the next try, but not a wrong one.
        if (size(of: temporary) ?? 0) >= file.size { try? manager.removeItem(at: temporary) }
        throw ModelHubError.wrongContent(file.name)
      }
      let final = folder.appendingPathComponent(file.name)
      guard rename(temporary.path, final.path) == 0 else {
        throw ModelHubError.cannotWrite(final.path)
      }
      done += file.size
      if !transfers { progress(done, model.bytes) }
    }

    // Weights of an earlier version would be read along with the new ones.
    let kept = Set(model.files.map(\.name))
    for old in try manager.contentsOfDirectory(atPath: folder.path)
    where !kept.contains(old)
      && (old.hasSuffix(".safetensors") || old == "model.safetensors.index.json"
        || old.hasSuffix(".partial"))
    {
      try manager.removeItem(at: folder.appendingPathComponent(old))
    }
    try JSONEncoder().encode(model)
      .write(to: folder.appendingPathComponent(Self.manifestName), options: .atomic)
    return folder
  }

  private func matches(_ url: URL, _ file: HubFile) throws -> Bool {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    func digest<H: HashFunction>(_ hash: inout H) throws -> String {
      while let chunk = try autoreleasepool(invoking: { try handle.read(upToCount: 4 << 20) }),
        !chunk.isEmpty
      {
        hash.update(data: chunk)
      }
      return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
    if file.hash.count == 64 {
      var hash = SHA256()
      return try digest(&hash) == file.hash
    }
    var hash = Insecure.SHA1()
    hash.update(data: Data("blob \(file.size)\0".utf8))
    return try digest(&hash) == file.hash
  }

  // MARK: - Requests

  private func request(_ url: URL) -> URLRequest {
    var request = URLRequest(url: url)
    request.setValue("Nabla", forHTTPHeaderField: "User-Agent")
    // The length listed is that of the file itself.
    request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
    if let token { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
    return request
  }

  /// A small answer held in memory.
  func data(_ url: URL, name: String, limit: Int, range: Range<Int>? = nil) async throws -> Data {
    var request = request(url)
    if let range {
      request.setValue(
        "bytes=\(range.lowerBound)-\(range.upperBound - 1)", forHTTPHeaderField: "Range")
    }
    let sink = MemorySink(limit: limit, partial: range != nil)
    try await perform(request, name: name, sink: sink)
    return sink.data
  }

  private func fetch(
    _ url: URL, name: String, into file: URL, from start: Int64, size: Int64,
    progress: @escaping @Sendable (Int64) -> Void
  ) async throws {
    var request = request(url)
    if start > 0 { request.setValue("bytes=\(start)-", forHTTPHeaderField: "Range") }
    let sink = try FileSink(file, start: start, size: size, progress: progress)
    defer { sink.close() }
    try await perform(request, name: name, sink: sink)
  }

  private func perform(_ request: URLRequest, name: String, sink: any Sink) async throws {
    let delegate = Transfer(name: name, home: endpoint, sink: sink)
    let session = URLSession(configuration: configuration(), delegate: delegate, delegateQueue: nil)
    defer { session.finishTasksAndInvalidate() }
    let task = session.dataTask(with: request)
    try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        delegate.continuation = continuation
        task.resume()
      }
    } onCancel: {
      task.cancel()
    }
  }
}

/// Where the bytes of a response go. Used from the session's queue, one call at a time.
private protocol Sink: AnyObject, Sendable {
  /// `status` is 200 for the whole thing or 206 for the part asked for.
  func begin(status: Int) throws
  func add(_ data: Data) throws
}

private final class MemorySink: Sink, @unchecked Sendable {
  private(set) var data = Data()
  let limit: Int
  let partial: Bool
  init(limit: Int, partial: Bool) { (self.limit, self.partial) = (limit, partial) }

  func begin(status: Int) throws {
    // A server that ignores the range would send the whole of a large file.
    if partial && status != 206 { throw ModelHubError.server(status, "a part of a file") }
  }

  func add(_ chunk: Data) throws {
    guard data.count + chunk.count <= limit else {
      throw ModelHubError.badListing("is larger than expected")
    }
    data.append(chunk)
  }
}

private final class FileSink: Sink, @unchecked Sendable {
  private let handle: FileHandle
  private let name: String
  private var count: Int64
  private var reported: Int64
  private let size: Int64
  private let progress: @Sendable (Int64) -> Void

  init(_ file: URL, start: Int64, size: Int64, progress: @escaping @Sendable (Int64) -> Void) throws {
    if start == 0 || !FileManager.default.fileExists(atPath: file.path) {
      guard FileManager.default.createFile(atPath: file.path, contents: nil) else {
        throw ModelHubError.cannotWrite(file.path)
      }
    }
    handle = try FileHandle(forWritingTo: file)
    try handle.seekToEnd()
    (name, count, reported, self.size, self.progress) = (
      file.lastPathComponent, start, start, size, progress)
  }

  func begin(status: Int) throws {
    // The whole file again, although only the rest was asked for.
    if status == 200 && count > 0 {
      try handle.truncate(atOffset: 0)
      try handle.seek(toOffset: 0)
      (count, reported) = (0, 0)
    }
  }

  func add(_ data: Data) throws {
    count += Int64(data.count)
    guard count <= size else { throw ModelHubError.wrongContent(name) }
    try handle.write(contentsOf: data)
    if count - reported >= 1_000_000 || count == size {
      reported = count
      progress(count)
    }
  }

  func close() { try? handle.close() }
}

private final class Transfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
  var continuation: CheckedContinuation<Void, any Error>?
  private let name: String
  private let home: URL
  private let sink: any Sink
  private var failure: (any Error)?

  init(name: String, home: URL, sink: any Sink) {
    (self.name, self.home, self.sink) = (name, home, sink)
  }

  /// Large files are served from another host, which must not see the token.
  func urlSession(
    _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void
  ) {
    var next = request
    // Never from an encrypted address to an open one.
    if home.scheme == "https" && next.url?.scheme != "https" {
      failure = ModelHubError.server(response.statusCode, "a redirect without encryption")
      completionHandler(nil)
      return
    }
    if next.url?.host != home.host || next.url?.port != home.port {
      next.setValue(nil, forHTTPHeaderField: "Authorization")
    }
    if let range = task.originalRequest?.value(forHTTPHeaderField: "Range") {
      next.setValue(range, forHTTPHeaderField: "Range")
    }
    completionHandler(next)
  }

  func urlSession(
    _ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
    completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void
  ) {
    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
    do {
      switch status {
      case 200, 206: try sink.begin(status: status)
      case 401, 404: throw ModelHubError.notFound(name)
      case 403: throw ModelHubError.refused(name)
      default: throw ModelHubError.server(status, response.url?.host ?? "the server")
      }
      completionHandler(.allow)
    } catch {
      failure = failure ?? error
      completionHandler(.cancel)
    }
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    guard failure == nil else { return }
    do { try sink.add(data) } catch {
      failure = error
      dataTask.cancel()
    }
  }

  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
    if let error = failure ?? error {
      continuation?.resume(throwing: error)
    } else {
      continuation?.resume()
    }
    continuation = nil
  }
}

/// Keeps two programs from writing the same files.
private struct Lock {
  private let descriptor: Int32

  init(_ url: URL) async throws {
    descriptor = open(url.path, O_CREAT | O_RDWR, 0o644)
    guard descriptor >= 0 else { throw ModelHubError.cannotWrite(url.path) }
    while flock(descriptor, LOCK_EX | LOCK_NB) != 0 {
      do { try await Task.sleep(for: .milliseconds(200)) } catch {
        close(descriptor)
        throw error
      }
    }
  }

  func release() {
    flock(descriptor, LOCK_UN)
    close(descriptor)
  }
}

extension CausalLanguageModel {
  /// Loads the model `name`, such as "Qwen/Qwen2.5-0.5B-Instruct", downloading it the first time.
  public static func load(
    _ name: String, revision: String = "main", hub: ModelHub = ModelHub(),
    progress: @escaping ModelHub.Progress = { _, _ in }
  ) async throws -> CausalLanguageModel {
    try CausalLanguageModel(
      directory: await hub.download(name, revision: revision, progress: progress))
  }
}
