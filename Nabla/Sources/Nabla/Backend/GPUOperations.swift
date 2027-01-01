@preconcurrency import Metal

// Decides where each `Float` operation runs, and queues the GPU ones. Every function returns
// nil when the CPU should do the work.

/// `.automatic` thresholds, measured with NablaBench.
private let elementThreshold = 4_000_000
/// Data already on the GPU stays there above this size, to avoid waiting for it.
private let residentThreshold = 1_024
private let matrixThreshold = 500_000_000

/// The broadcast strides used to read `source` as `target`, or nil if it does not broadcast.
func broadcastStrides(from source: [Int], to target: [Int]) -> [Int]? {
  let padding = target.count - source.count
  guard padding >= 0, broadcastShape(source, target) == target else { return nil }
  let strides = rowMajorStrides(source)
  return (0..<target.count).map { axis in
    axis < padding || source[axis - padding] == 1 ? 0 : strides[axis - padding]
  }
}

extension Tensor {
  /// The GPU backend, if an operation of this size on these inputs belongs there.
  static func gpu(work: Int, threshold: Int, inputs: [Tensor], outputs: Int) -> MetalBackend? {
    guard Element.self == Float.self, outputs > 0, inputs.allSatisfy({ $0.count > 0 }),
      outputs < Int32.max, inputs.allSatisfy({ $0.count < Int32.max })
    else { return nil }
    switch Compute.device {
    case .cpu: return nil
    case .gpu:
      guard let metal = MetalBackend.shared else { preconditionFailure("there is no Metal GPU") }
      return metal
    case .automatic:
      let resident = work >= residentThreshold && inputs.contains { $0.storage.isOnlyOnGPU }
      return work >= threshold || resident ? MetalBackend.shared : nil
    }
  }

  /// Queues a kernel writing `count` elements into a new tensor.
  private static func queued(
    _ metal: MetalBackend, _ kernel: MetalKernel, shape: [Int], inputs: [Tensor],
    parameters: [UInt32], threads: Int
  ) -> Tensor {
    let count = elementCount(shape)
    let resident: Storage<Element>.Resident = metal.run(
      kernel, inputs: inputs.map { $0.storage.buffer(on: metal) },
      outputBytes: count * MemoryLayout<Element>.stride, parameters: parameters, threads: threads)
    return Tensor(shape: shape, storage: Storage(count: count, resident: resident))
  }
}

extension Tensor where Element: FloatingElement {
  func gpuApply(_ operation: UnaryOperation<Element>) -> Tensor? {
    guard let metal = Self.gpu(work: count, threshold: elementThreshold, inputs: [self], outputs: count)
    else { return nil }
    let (code, value): (UInt32, Element)
    switch operation {
    case .negate: (code, value) = (0, 0)
    case .exp: (code, value) = (1, 0)
    case .log: (code, value) = (2, 0)
    case .sqrt: (code, value) = (3, 0)
    case .tanh: (code, value) = (4, 0)
    case .relu: (code, value) = (5, 0)
    case .sigmoid: (code, value) = (6, 0)
    case .multiply(let y): (code, value) = (7, y)
    case .divide(let y): (code, value) = (8, y)
    case .power(let p): (code, value) = (9, p)
    case .reciprocal: (code, value) = (10, 0)
    case .halfReciprocal: (code, value) = (11, 0)
    case .oneMinusSquare: (code, value) = (12, 0)
    case .isPositive: (code, value) = (13, 0)
    case .sigmoidSlope: (code, value) = (14, 0)
    case .powerSlope(let p): (code, value) = (15, p)
    }
    return Self.queued(
      metal, .unary, shape: shape, inputs: [self],
      parameters: [code, Float(value).bitPattern], threads: count)
  }

  static func gpuCombine(
    _ a: Tensor, _ b: Tensor, _ operation: BinaryOperation, shape: [Int]
  ) -> Tensor? {
    let count = elementCount(shape)
    guard let metal = gpu(work: count, threshold: elementThreshold, inputs: [a, b], outputs: count)
    else { return nil }
    // A single element operand is read in place; other shapes are expanded first.
    let left = a.count == 1 || a.shape == shape ? a : a.expanded(to: shape)
    let right = b.count == 1 || b.shape == shape ? b : b.expanded(to: shape)
    let code: UInt32
    switch operation {
    case .add: code = 0
    case .subtract: code = 1
    case .multiply: code = 2
    case .divide: code = 3
    case .equal: code = 4
    }
    return queued(
      metal, .binary, shape: shape, inputs: [left, right],
      parameters: [code, left.count == 1 ? 0 : 1, right.count == 1 ? 0 : 1], threads: count)
  }

  /// A tensor of `newShape` that reads this one with `strides`: broadcasting and transposing.
  func gpuStrided(_ newShape: [Int], _ strides: [Int]) -> Tensor? {
    let total = elementCount(newShape)
    guard newShape.count <= 8,
      let metal = Self.gpu(work: total, threshold: elementThreshold, inputs: [self], outputs: total)
    else { return nil }
    let parameters = [UInt32(newShape.count)] + newShape.map { UInt32($0) }
      + Array(repeating: 0, count: 8 - newShape.count) + strides.map { UInt32($0) }
      + Array(repeating: 0, count: 8 - strides.count)
    return Self.queued(
      metal, .strided, shape: newShape, inputs: [self], parameters: parameters, threads: total)
  }

  /// Reduces the middle of `[outer, size, inner]`, in chunks so that many threads share it.
  private func gpuReduced(
    _ metal: MetalBackend, outer: Int, size: Int, inner: Int, largest: Bool
  ) -> Tensor {
    let chunk = 256
    let chunks = (size + chunk - 1) / chunk
    let partial = Self.queued(
      metal, .reduce, shape: [outer, chunks, inner], inputs: [self],
      parameters: [UInt32(size), UInt32(inner), UInt32(chunk), UInt32(chunks), largest ? 1 : 0],
      threads: outer * chunks * inner)
    if chunks == 1 { return partial }
    return partial.gpuReduced(metal, outer: outer, size: chunks, inner: inner, largest: largest)
  }

  func gpuMaximum(outer: Int, size: Int, inner: Int, shape newShape: [Int]) -> Tensor? {
    guard
      let metal = Self.gpu(
        work: count, threshold: elementThreshold, inputs: [self], outputs: outer * inner)
    else { return nil }
    return gpuReduced(metal, outer: outer, size: size, inner: inner, largest: true)
      .reshaped(to: newShape)
  }

  func gpuSummed(to target: [Int]) -> Tensor? {
    let padding = rank - target.count
    guard padding >= 0, broadcastShape(target, shape) == shape,
      let metal = Self.gpu(
        work: count, threshold: elementThreshold, inputs: [self], outputs: elementCount(target))
    else { return nil }
    var result = self
    var current = shape
    // One repeated axis at a time.
    for axis in 0..<rank where (axis < padding ? 1 : target[axis - padding]) != current[axis] {
      result = result.gpuReduced(
        metal, outer: elementCount(Array(current[..<axis])), size: current[axis],
        inner: elementCount(Array(current[(axis + 1)...])), largest: false)
      current[axis] = 1
      result = result.reshaped(to: current)
    }
    return result.reshaped(to: target)
  }

  func gpuPatches(_ window: Window) -> Tensor? {
    gpuWindowed(window, kernel: .patches, shape: window.output)
  }

  func gpuUnpatches(_ window: Window) -> Tensor? {
    gpuWindowed(window, kernel: .unpatches, shape: window.input)
  }

  private func gpuWindowed(_ window: Window, kernel: MetalKernel, shape newShape: [Int]) -> Tensor? {
    let total = elementCount(newShape)
    guard
      let metal = Self.gpu(work: total, threshold: elementThreshold, inputs: [self], outputs: total)
    else { return nil }
    let parameters = (window.input + [window.height, window.width, window.stride, window.padding]
      + [window.output[1], window.output[2]]).map { UInt32($0) }
    return Self.queued(
      metal, kernel, shape: newShape, inputs: [self], parameters: parameters, threads: total)
  }

  static func gpuMatmul(_ a: Tensor, _ b: Tensor, shape: [Int]) -> Tensor? {
    let (rows, columns) = (shape[shape.count - 2], shape[shape.count - 1])
    let inner = a.shape[a.rank - 1]
    let batches = elementCount(Array(shape.dropLast(2)))
    guard
      let metal = gpu(
        work: rows * inner * columns, threshold: matrixThreshold, inputs: [a, b],
        outputs: elementCount(shape))
    else { return nil }
    let resident: Storage<Element>.Resident = metal.matrixProduct(
      a.storage.buffer(on: metal), b.storage.buffer(on: metal), batches: batches, rows: rows,
      inner: inner, columns: columns)
    return Tensor(shape: shape, storage: Storage(count: elementCount(shape), resident: resident))
  }
}
