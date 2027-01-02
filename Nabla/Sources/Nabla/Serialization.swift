import Foundation

// Weight files: "NBLA", a version, the tensor count, then each tensor's rank, sizes and
// Float32 values, all little endian. Tensors are stored in the order the model declares them.
// Optimizer files are "NBLO", a version, the optimizer kind, its numbers, then tensors in the
// same layout.

public enum WeightError: Error, CustomStringConvertible, Equatable {
  case notAWeightFile
  case wrongTensorCount(file: Int, model: Int)
  case wrongShape(index: Int, file: [Int], model: [Int])
  case wrongOptimizer

  public var description: String {
    switch self {
    case .notAWeightFile: return "not a Nabla weight file, or it is damaged"
    case .wrongTensorCount(let file, let model):
      return "the file has \(file) tensors and the model has \(model)"
    case .wrongShape(let index, let file, let model):
      return "tensor \(index) is \(file) in the file and \(model) in the model"
    case .wrongOptimizer: return "the file holds the state of a different kind of optimizer"
    }
  }
}

private let weightMagic = Data("NBLA".utf8)
private let optimizerMagic = Data("NBLO".utf8)

func tensors<Vector: ParameterVector>(of vector: Vector) -> [Tensor<Float>] {
  var result: [Tensor<Float>] = []
  var copy = vector
  copy.combine(vector) { value, _ in result.append(value) }
  return result
}

/// `vector` with its tensors replaced, in the order `tensors(of:)` lists them.
func replacing<Vector: ParameterVector>(
  _ vector: Vector, with values: [Tensor<Float>]
) -> Vector {
  var result = vector
  var next = 0
  result.combine(vector) { value, _ in
    value = values[next]
    next += 1
  }
  return result
}

/// The tangent of an array of layers, whose elements are named by their position.
protocol IndexedVector {
  var elements: [Any] { get }
}

extension Array.DifferentiableView: IndexedVector {
  var elements: [Any] { base }
}

private func joined(_ path: String, _ label: String) -> String {
  path.isEmpty ? label : path + "." + label
}

/// The parts of a value, each with the name it adds to a path.
private func parts(of value: Any) -> [(label: String, value: Any)] {
  let elements = (value as? IndexedVector)?.elements ?? (value as? [Any])
  if let elements { return elements.enumerated().map { (String($0.offset), $0.element) } }
  return Mirror(reflecting: value).children.enumerated().map {
    ($0.element.label ?? String($0.offset), $0.element.value)
  }
}

/// Property paths to the tensors of a gradient-like value, in the order `tensors(of:)` lists them.
private func names(in value: Any, at path: String) -> [String] {
  if value is Tensor<Float> { return [path.isEmpty ? "tensor" : path] }
  return parts(of: value).flatMap { names(in: $0.value, at: joined(path, $0.label)) }
}

/// The batch normalization statistics inside a model, in the order the model declares them,
/// each with the path to the layer that owns it.
private func statistics(
  in value: Any, at path: String = ""
) -> [(path: String, record: RunningStatistics)] {
  if let found = value as? RunningStatistics { return [(path, found)] }
  if value is Tensor<Float> || value is RandomSource { return [] }
  return parts(of: value).flatMap { part in
    statistics(
      in: part.value, at: part.value is RunningStatistics ? path : joined(path, part.label))
  }
}

private struct Writer {
  var data: Data

  mutating func number(_ value: UInt64) {
    withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
  }
  mutating func number(_ value: Float) { number(UInt64(value.bitPattern)) }

  mutating func tensors(_ list: [Tensor<Float>]) {
    number(UInt64(list.count))
    for tensor in list {
      number(UInt64(tensor.rank))
      for size in tensor.shape { number(UInt64(size)) }
      tensor.values.withUnsafeBytes { data.append(contentsOf: $0) }
    }
  }
}

private struct Reader {
  let data: Data
  var position: Int

  init(_ url: URL, magic: Data) throws {
    data = try Data(contentsOf: url)
    position = magic.count
    guard data.prefix(magic.count) == magic, try count() == 1 else {
      throw WeightError.notAWeightFile
    }
  }

  mutating func number() throws -> UInt64 {
    guard position + 8 <= data.count else { throw WeightError.notAWeightFile }
    let number = data.withUnsafeBytes {
      $0.loadUnaligned(fromByteOffset: position, as: UInt64.self)
    }
    position += 8
    return UInt64(littleEndian: number)
  }

  /// A number that counts something in the file, so it cannot exceed the file's size.
  mutating func count() throws -> Int {
    guard let value = Int(exactly: try number()), value <= data.count else {
      throw WeightError.notAWeightFile
    }
    return value
  }

  mutating func float() throws -> Float {
    guard let bits = UInt32(exactly: try number()) else { throw WeightError.notAWeightFile }
    return Float(bitPattern: bits)
  }

  /// Reads tensors that must match `expected` in number and shape, and must end the file.
  mutating func tensors(matching expected: [Tensor<Float>]) throws -> [Tensor<Float>] {
    let found = try count()
    guard found == expected.count else {
      throw WeightError.wrongTensorCount(file: found, model: expected.count)
    }
    var loaded: [Tensor<Float>] = []
    for (index, tensor) in expected.enumerated() {
      let rank = try count()
      guard rank <= 16 else { throw WeightError.notAWeightFile }
      let shape = try (0..<rank).map { _ in try count() }
      guard shape == tensor.shape else {
        throw WeightError.wrongShape(index: index, file: shape, model: tensor.shape)
      }
      let bytes = tensor.count * MemoryLayout<Float>.stride
      guard position + bytes <= data.count else { throw WeightError.notAWeightFile }
      let values = [Float](unsafeUninitializedCapacity: tensor.count) { buffer, initialized in
        data.copyBytes(to: buffer, from: position..<position + bytes)
        initialized = tensor.count
      }
      position += bytes
      loaded.append(Tensor(shape: shape, values: values))
    }
    guard position == data.count else { throw WeightError.notAWeightFile }
    return loaded
  }
}

extension ParameterContainer {
  public func saveWeights(to url: URL) throws {
    var writer = Writer(data: weightMagic)
    writer.number(UInt64(1))
    writer.tensors(
      tensors(of: parameterValues)
        + statistics(in: self).flatMap { [$0.record.mean, $0.record.variance] })
    try writer.data.write(to: url, options: .atomic)
  }

  /// Replaces every parameter and batch statistic. The model is left unchanged if the file
  /// does not match it.
  public mutating func loadWeights(from url: URL) throws {
    var reader = try Reader(url, magic: weightMagic)
    let parameters = tensors(of: parameterValues)
    let records = statistics(in: self).map(\.record)
    var loaded = try reader.tensors(
      matching: parameters + records.flatMap { [$0.mean, $0.variance] })
    for record in records.reversed() {
      record.variance = loaded.removeLast()
      record.mean = loaded.removeLast()
    }
    parameterValues = replacing(parameterValues, with: loaded)
  }
}

extension ParameterContainer {
  /// Every parameter, then every batch normalization statistic, named by the properties that
  /// lead to it, such as `layers.0.weight` or `norm.running_mean`.
  public var namedTensors: [(name: String, tensor: Tensor<Float>)] {
    let values = tensors(of: parameterValues)
    let parameterNames = names(in: parameterValues, at: "")
    precondition(parameterNames.count == values.count, "every parameter needs a name")
    let records = statistics(in: self).flatMap {
      [
        (name: joined($0.path, "running_mean"), tensor: $0.record.mean),
        (name: joined($0.path, "running_var"), tensor: $0.record.variance),
      ]
    }
    return zip(parameterNames, values).map { (name: $0, tensor: $1) } + records
  }

  /// `namedTensors` as stored tensors, under the names `renaming` gives them.
  public func safeTensors(renaming: (String) -> String = { $0 }) throws -> [String: SafeTensor] {
    var result: [String: SafeTensor] = [:]
    for (name, tensor) in namedTensors {
      let stored = renaming(name)
      guard result.updateValue(SafeTensor(tensor), forKey: stored) == nil else {
        throw SafeTensorsError.duplicateName(stored)
      }
    }
    return result
  }

  /// Saves the weights by name. Layouts are Nabla's: `Dense` weights are `[inputs, outputs]`
  /// and convolutions are channels last.
  public func saveSafeTensors(
    to url: URL, metadata: [String: String] = [:], renaming: (String) -> String = { $0 }
  ) throws {
    try SafeTensors.write(safeTensors(renaming: renaming), to: url, metadata: metadata)
  }

  /// Replaces every parameter and batch statistic with the tensor of the same name. Floating
  /// point types are converted. The model is left unchanged if anything does not match.
  public mutating func loadSafeTensors(
    from url: URL, allowingUnused: Bool = false, renaming: (String) -> String = { $0 }
  ) throws {
    try load(SafeTensors(contentsOf: url), allowingUnused: allowingUnused, renaming: renaming)
  }

  public mutating func load(
    _ file: SafeTensors, allowingUnused: Bool = false, renaming: (String) -> String = { $0 }
  ) throws {
    let expected = namedTensors
    let stored = expected.map { renaming($0.name) }
    var seen = Set<String>()
    for name in stored where !seen.insert(name).inserted {
      throw SafeTensorsError.duplicateName(name)
    }
    let missing = stored.filter { file[$0] == nil }
    guard missing.isEmpty else { throw SafeTensorsError.missing(missing) }
    let unused = file.names.filter { !seen.contains($0) }
    guard allowingUnused || unused.isEmpty else { throw SafeTensorsError.unused(unused) }
    var loaded: [Tensor<Float>] = []
    for (name, entry) in zip(stored, expected) {
      let tensor = file[name]!
      guard tensor.shape == entry.tensor.shape else {
        throw SafeTensorsError.wrongShape(name: name, file: tensor.shape, model: entry.tensor.shape)
      }
      loaded.append(try tensor.tensor())
    }
    let records = statistics(in: self).map(\.record)
    for record in records.reversed() {
      record.variance = loaded.removeLast()
      record.mean = loaded.removeLast()
    }
    parameterValues = replacing(parameterValues, with: loaded)
  }
}

extension SGD {
  /// Writes the momentum and settings. Save the weights separately.
  public func saveState(to url: URL) throws {
    var writer = Writer(data: optimizerMagic)
    writer.number(UInt64(1))
    writer.number(UInt64(1))  // SGD
    writer.number(learningRate)
    writer.number(momentum)
    writer.tensors(tensors(of: velocity))
    try writer.data.write(to: url, options: .atomic)
  }

  /// Restores a saved state. The optimizer is left unchanged if the file does not match.
  public mutating func loadState(from url: URL) throws {
    var reader = try Reader(url, magic: optimizerMagic)
    guard try reader.number() == 1 else { throw WeightError.wrongOptimizer }
    let (rate, momentum) = (try reader.float(), try reader.float())
    let loaded = try reader.tensors(matching: tensors(of: velocity))
    velocity = replacing(velocity, with: loaded)
    learningRate = rate
    self.momentum = momentum
  }
}

extension Adam {
  /// Writes the moments, step count and settings. Save the weights separately.
  public func saveState(to url: URL) throws {
    var writer = Writer(data: optimizerMagic)
    writer.number(UInt64(1))
    writer.number(UInt64(2))  // Adam
    for setting in [learningRate, beta1, beta2, epsilon, weightDecay] { writer.number(setting) }
    writer.number(UInt64(steps))
    writer.tensors(tensors(of: first) + tensors(of: second))
    try writer.data.write(to: url, options: .atomic)
  }

  /// Restores a saved state. The optimizer is left unchanged if the file does not match.
  public mutating func loadState(from url: URL) throws {
    var reader = try Reader(url, magic: optimizerMagic)
    guard try reader.number() == 2 else { throw WeightError.wrongOptimizer }
    let settings = try (0..<5).map { _ in try reader.float() }
    guard let savedSteps = Int(exactly: try reader.number()) else {
      throw WeightError.notAWeightFile
    }
    let expected = tensors(of: first)
    let loaded = try reader.tensors(matching: expected + tensors(of: second))
    first = replacing(first, with: Array(loaded[..<expected.count]))
    second = replacing(second, with: Array(loaded[expected.count...]))
    (learningRate, beta1, beta2, epsilon, weightDecay) =
      (settings[0], settings[1], settings[2], settings[3], settings[4])
    steps = savedSteps
  }
}

extension Adadelta {
  /// Writes the running averages and settings. Save the weights separately.
  public func saveState(to url: URL) throws {
    var writer = Writer(data: optimizerMagic)
    writer.number(UInt64(1))
    writer.number(UInt64(3))  // Adadelta
    for setting in [learningRate, rho, epsilon, weightDecay] { writer.number(setting) }
    writer.tensors(tensors(of: squares) + tensors(of: changes))
    try writer.data.write(to: url, options: .atomic)
  }

  /// Restores a saved state. The optimizer is left unchanged if the file does not match.
  public mutating func loadState(from url: URL) throws {
    var reader = try Reader(url, magic: optimizerMagic)
    guard try reader.number() == 3 else { throw WeightError.wrongOptimizer }
    let settings = try (0..<4).map { _ in try reader.float() }
    let expected = tensors(of: squares)
    let loaded = try reader.tensors(matching: expected + tensors(of: changes))
    squares = replacing(squares, with: Array(loaded[..<expected.count]))
    changes = replacing(changes, with: Array(loaded[expected.count...]))
    (learningRate, rho, epsilon, weightDecay) =
      (settings[0], settings[1], settings[2], settings[3])
  }
}
