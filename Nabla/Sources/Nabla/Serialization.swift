import Foundation

// Weight files: "NBLA", a version, the tensor count, then each tensor's rank, sizes and
// Float32 values, all little endian. Tensors are stored in the order the model declares them.

public enum WeightError: Error, CustomStringConvertible, Equatable {
  case notAWeightFile
  case wrongTensorCount(file: Int, model: Int)
  case wrongShape(index: Int, file: [Int], model: [Int])

  public var description: String {
    switch self {
    case .notAWeightFile: return "not a Nabla weight file, or it is damaged"
    case .wrongTensorCount(let file, let model):
      return "the file has \(file) tensors and the model has \(model)"
    case .wrongShape(let index, let file, let model):
      return "tensor \(index) is \(file) in the file and \(model) in the model"
    }
  }
}

private let magic = Data("NBLA".utf8)

extension ParameterContainer {
  private var parameterTensors: [Tensor<Float>] {
    var tensors: [Tensor<Float>] = []
    var copy = parameterValues
    copy.combine(copy) { value, _ in tensors.append(value) }
    return tensors
  }

  public func saveWeights(to url: URL) throws {
    var data = magic
    func append(_ number: Int) {
      withUnsafeBytes(of: UInt64(number).littleEndian) { data.append(contentsOf: $0) }
    }
    let tensors = parameterTensors
    append(1)
    append(tensors.count)
    for tensor in tensors {
      append(tensor.rank)
      tensor.shape.forEach(append)
      tensor.values.withUnsafeBytes { data.append(contentsOf: $0) }
    }
    try data.write(to: url, options: .atomic)
  }

  /// Replaces every parameter. The model is left unchanged if the file does not match it.
  public mutating func loadWeights(from url: URL) throws {
    let data = try Data(contentsOf: url)
    var position = magic.count
    func read() throws -> Int {
      guard position + 8 <= data.count else { throw WeightError.notAWeightFile }
      let number = data.withUnsafeBytes {
        $0.loadUnaligned(fromByteOffset: position, as: UInt64.self)
      }
      position += 8
      guard let value = Int(exactly: UInt64(littleEndian: number)), value <= data.count else {
        throw WeightError.notAWeightFile
      }
      return value
    }
    guard data.prefix(magic.count) == magic, try read() == 1 else {
      throw WeightError.notAWeightFile
    }
    let current = parameterTensors
    let count = try read()
    guard count == current.count else {
      throw WeightError.wrongTensorCount(file: count, model: current.count)
    }
    var loaded: [Tensor<Float>] = []
    for (index, tensor) in current.enumerated() {
      let rank = try read()
      guard rank <= 16 else { throw WeightError.notAWeightFile }
      let shape = try (0..<rank).map { _ in try read() }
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

    var replacement = parameterValues
    var next = 0
    replacement.combine(replacement) { value, _ in
      value = loaded[next]
      next += 1
    }
    parameterValues = replacement
  }
}
