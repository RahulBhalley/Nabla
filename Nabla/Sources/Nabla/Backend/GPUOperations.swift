@preconcurrency import Metal

// Decides where each `Float` or `Float16` operation runs, and queues the GPU ones. Every function returns
// nil when the CPU should do the work.

/// `.automatic` thresholds, measured with NablaBench.
private let elementThreshold = 4_000_000
/// For windows, gathers and rearranging, which the CPU does with plain indexed loops.
private let loopThreshold = 65_536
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
    guard Element.self == Float.self || Element.self == Float16.self, outputs > 0, inputs.allSatisfy({ $0.count > 0 }),
      outputs < Int32.max, inputs.allSatisfy({ $0.count < Int32.max })
    else { return nil }
    switch Compute.device {
    case .cpu: return nil
    case .gpu:
      guard let metal = MetalBackend.shared else { preconditionFailure("there is no Metal GPU") }
      return metal
    case .automatic:
      // Data that exists only on the GPU stays there, however small: fetching it would stall
      // until the GPU had done all its queued work, leaving it idle while the CPU caught up.
      let resident = inputs.contains { $0.storage.isOnlyOnGPU }
      return work >= threshold || resident ? MetalBackend.shared : nil
    }
  }

  static var isHalf: Bool { MemoryLayout<Element>.stride == 2 }

  /// Queues a kernel writing `count` elements into a new tensor.
  static func queued(
    _ metal: MetalBackend, _ kernel: MetalKernel, shape: [Int], inputs: [Tensor],
    parameters: [UInt32], threads: Int, indices: [[UInt32]] = []
  ) -> Tensor {
    let count = elementCount(shape)
    // The inputs must outlive the encoding, or their buffers could be reused for the output.
    let resident: Storage<Element>.Resident = withExtendedLifetime(inputs) {
      metal.run(
        kernel,
        inputs: inputs.map { $0.storage.buffer(on: metal) }
          + indices.map { list in list.withUnsafeBytes { metal.makeBuffer(copying: $0) } },
        outputBytes: count * MemoryLayout<Element>.stride, parameters: parameters,
        threads: threads, half: isHalf)
    }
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
    case .abs: (code, value) = (16, 0)
    case .sign: (code, value) = (17, 0)
    case .erf: (code, value) = (18, 0)
    case .softplus: (code, value) = (19, 0)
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
    // An operand that repeats along the leading axes only, such as a bias or a scalar, is read
    // in place; other shapes are expanded first.
    func operand(_ t: Tensor) -> Tensor {
      let trimmed = t.shape.drop { $0 == 1 }
      return shape.suffix(trimmed.count).elementsEqual(trimmed) ? t : t.expanded(to: shape)
    }
    let (left, right) = (operand(a), operand(b))
    let code: UInt32
    switch operation {
    case .add: code = 0
    case .subtract: code = 1
    case .multiply: code = 2
    case .divide: code = 3
    case .equal: code = 4
    case .maximum: code = 5
    case .greaterOrEqual: code = 6
    }
    return queued(
      metal, .binary, shape: shape, inputs: [left, right],
      parameters: [code, UInt32(left.count), UInt32(right.count)], threads: count)
  }

  /// A tensor of `newShape` that reads this one with `strides`: broadcasting and transposing.
  func gpuStrided(_ newShape: [Int], _ strides: [Int], start: Int = 0) -> Tensor? {
    let total = elementCount(newShape)
    guard newShape.count <= 8,
      let metal = Self.gpu(work: total, threshold: loopThreshold, inputs: [self], outputs: total)
    else { return nil }
    let parameters = [UInt32(newShape.count)] + newShape.map { UInt32($0) }
      + Array(repeating: 0, count: 8 - newShape.count) + strides.map { UInt32($0) }
      + Array(repeating: 0, count: 8 - strides.count) + [UInt32(start)]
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

  func gpuArgmax(outer: Int, size: Int, inner: Int, shape newShape: [Int]) -> Tensor<Int32>? {
    let total = outer * inner
    guard
      let metal = Self.gpu(work: count, threshold: elementThreshold, inputs: [self], outputs: total)
    else { return nil }
    let resident: Storage<Int32>.Resident = withExtendedLifetime(self) {
      metal.run(
        .argmax, inputs: [storage.buffer(on: metal)],
        outputBytes: total * MemoryLayout<Int32>.stride,
        parameters: [UInt32(size), UInt32(inner)], threads: total, half: Self.isHalf)
    }
    return Tensor<Int32>(shape: newShape, storage: Storage(count: total, resident: resident))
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
      let metal = Self.gpu(
        work: Swift.max(total, count), threshold: loopThreshold, inputs: [self], outputs: total)
    else { return nil }
    let numbers =
      [window.input[4]] + window.input[1...3] + window.size + window.stride + window.padding
      + window.dilation + window.places
    let parameters = numbers.map { UInt32($0) }
    return Self.queued(
      metal, kernel, shape: newShape, inputs: [self], parameters: parameters, threads: total)
  }

  /// This tensor converted between `Float` and `Float16`.
  func gpuConverted<Other: FloatingElement>(to type: Other.Type) -> Tensor<Other>? {
    guard Other.self == Float.self || Other.self == Float16.self,
      let metal = Self.gpu(work: count, threshold: elementThreshold, inputs: [self], outputs: count)
    else { return nil }
    let resident: Storage<Other>.Resident = withExtendedLifetime(self) {
      metal.run(
        .convert, inputs: [storage.buffer(on: metal)],
        outputBytes: count * MemoryLayout<Other>.stride, parameters: [0], threads: count,
        half: Self.isHalf)
    }
    return Tensor<Other>(shape: shape, storage: Storage(count: count, resident: resident))
  }

  static func gpuJoined(
    _ a: Tensor, _ b: Tensor, leftBlock: Int, rightBlock: Int, shape: [Int]
  ) -> Tensor? {
    let total = elementCount(shape)
    guard let metal = gpu(work: total, threshold: elementThreshold, inputs: [a, b], outputs: total)
    else { return nil }
    return queued(
      metal, .join, shape: shape, inputs: [a, b],
      parameters: [UInt32(leftBlock), UInt32(rightBlock)], threads: total)
  }

  /// Puts this slice, starting at `first` along `axis`, into zeros of shape `full`.
  func gpuPlaced(into full: [Int], first: Int, axis: Int) -> Tensor? {
    let total = elementCount(full)
    guard
      let metal = Self.gpu(work: total, threshold: elementThreshold, inputs: [self], outputs: total)
    else { return nil }
    let inner = elementCount(Array(full[(axis + 1)...]))
    return Self.queued(
      metal, .place, shape: full, inputs: [self],
      parameters: [inner, full[axis], first, shape[axis]].map { UInt32($0) }, threads: total)
  }

  /// Rows of this tensor, in the order of `indices`, which the caller has checked.
  func gpuTaken(_ indices: [Int32], width: Int, shape newShape: [Int]) -> Tensor? {
    let total = elementCount(newShape)
    guard
      let metal = Self.gpu(work: total, threshold: elementThreshold, inputs: [self], outputs: total)
    else { return nil }
    return Self.queued(
      metal, .take, shape: newShape, inputs: [self], parameters: [UInt32(width)], threads: total,
      indices: [indices.map { UInt32($0) }])
  }

  /// Adds row `p` of this tensor into row `indices[p]` of zeros of shape `full`.
  func gpuUntaken(_ indices: [Int32], width: Int, full: [Int], largest: Bool = false) -> Tensor? {
    let total = elementCount(full)
    guard
      let metal = Self.gpu(work: total, threshold: elementThreshold, inputs: [self], outputs: total)
    else { return nil }
    var starts = [UInt32](repeating: 0, count: full[0] + 1)
    for index in indices { starts[Int(index) + 1] += 1 }
    for row in 0..<full[0] { starts[row + 1] += starts[row] }
    var next = starts
    var positions = [UInt32](repeating: 0, count: indices.count)
    for (position, index) in indices.enumerated() {
      positions[Int(next[Int(index)])] = UInt32(position)
      next[Int(index)] += 1
    }
    return Self.queued(
      metal, .untake, shape: full, inputs: [self], parameters: [UInt32(width), largest ? 1 : 0],
      threads: total,
      indices: [starts, positions])
  }

  /// `self[from[i]]` for each element of the result, or `fill` where `from[i]` is negative.
  func gpuGathered(_ from: [Int], shape newShape: [Int], fill: Element) -> Tensor? {
    let total = elementCount(newShape)
    guard
      let metal = Self.gpu(work: total, threshold: loopThreshold, inputs: [self], outputs: total)
    else { return nil }
    return Self.queued(
      metal, .gather, shape: newShape, inputs: [self], parameters: [Float(fill).bitPattern],
      threads: total, indices: [from.map { $0 < 0 ? UInt32.max : UInt32($0) }])
  }

  /// `gpuGathered` of one element per row. The size of this tensor, not of the small result,
  /// decides the device, so that a large one is not copied to main memory.
  func gpuPicked(_ places: [Int]) -> Tensor? {
    guard
      let metal = Self.gpu(
        work: count, threshold: elementThreshold, inputs: [self], outputs: places.count)
    else { return nil }
    return Self.queued(
      metal, .gather, shape: [places.count], inputs: [self], parameters: [Float(0).bitPattern],
      threads: places.count, indices: [places.map { $0 < 0 ? UInt32.max : UInt32($0) }])
  }

  /// `[rows, classes]` zeros with element `row` of this tensor in column `labels[row]`.
  func gpuUnpicked(_ labels: [Int32], into full: [Int]) -> Tensor? {
    let total = elementCount(full)
    guard
      let metal = Self.gpu(work: total, threshold: elementThreshold, inputs: [self], outputs: total)
    else { return nil }
    return Self.queued(
      metal, .unpick, shape: full, inputs: [self], parameters: [UInt32(full[1])], threads: total,
      indices: [labels.map { $0 < 0 ? UInt32.max : UInt32($0) }])
  }

  /// The reverse of `gpuGathered`: adds each element into position `from[i]` of zeros.
  func gpuScattered(_ from: [Int], into full: [Int]) -> Tensor? {
    let total = elementCount(full)
    guard
      let metal = Self.gpu(work: total, threshold: loopThreshold, inputs: [self], outputs: total)
    else { return nil }
    var starts = [UInt32](repeating: 0, count: total + 1)
    for index in from where index >= 0 { starts[index + 1] += 1 }
    for row in 0..<total { starts[row + 1] += starts[row] }
    var next = starts
    var positions = [UInt32](repeating: 0, count: Swift.max(Int(starts[total]), 1))
    for (position, index) in from.enumerated() where index >= 0 {
      positions[Int(next[index])] = UInt32(position)
      next[index] += 1
    }
    return Self.queued(
      metal, .untake, shape: full, inputs: [self], parameters: [1, 0], threads: total,
      indices: [starts, positions])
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
    let resident: Storage<Element>.Resident = withExtendedLifetime((a, b)) {
      metal.matrixProduct(
        a.storage.buffer(on: metal), b.storage.buffer(on: metal), batches: batches, rows: rows,
        inner: inner, columns: columns)
    }
    return Tensor(shape: shape, storage: Storage(count: elementCount(shape), resident: resident))
  }
}

extension Tensor where Element: FloatingElement {
  /// `dropoutMask` made on the GPU, so that it need not be filled on the CPU and uploaded.
  static func gpuDropoutMask(_ shape: [Int], rate: Float, key: UInt64) -> Tensor? {
    let count = elementCount(shape)
    guard let metal = gpu(work: count, threshold: loopThreshold, inputs: [], outputs: count)
    else { return nil }
    return queued(
      metal, .dropoutMask, shape: shape, inputs: [],
      parameters: [
        UInt32(truncatingIfNeeded: key), UInt32(truncatingIfNeeded: key >> 32), rate.bitPattern,
        (1 / (1 - rate)).bitPattern,
      ], threads: count)
  }
}

extension Tensor where Element == Float {
  /// `[rows, inner]` times `Float16` weights `[inner, columns]`, without widening the weights.
  static func gpuMatmul(_ a: Tensor, halfWeights b: Tensor<Float16>) -> Tensor? {
    let (rows, inner, columns) = (a.shape[0], a.shape[1], b.shape[1])
    // The GPU whenever it may be used: widening large weights on the CPU costs more than any
    // small product saves.
    guard Compute.device != .cpu, rows > 0, columns > 0, b.count > 0, let metal = MetalBackend.shared
    else { return nil }
    let resident: Storage<Float>.Resident = withExtendedLifetime((a, b)) {
      metal.matrixProduct(
        a.storage.buffer(on: metal), b.storage.buffer(on: metal), batches: 1, rows: rows,
        inner: inner, columns: columns, halfWeights: true)
    }
    return Tensor(shape: [rows, columns], storage: Storage(count: rows * columns, resident: resident))
  }

  /// `scaledDotProductAttention` in one kernel, which never builds the table of scores.
  static func gpuAttention(
    _ queries: Tensor, _ keys: Tensor, _ values: Tensor, causal: Bool
  ) -> Tensor? {
    let (batch, heads, count, size) = (
      queries.shape[0], queries.shape[1], queries.shape[2], queries.shape[3])
    let (groups, total, valueSize) = (keys.shape[1], keys.shape[2], values.shape[3])
    let shape = [batch, heads, count, valueSize]
    // The kernel works four numbers at a time and holds at most 256 of a value.
    guard size % 4 == 0, valueSize % 4 == 0, valueSize <= 256,
      let metal = gpu(
        work: batch * heads * count * total * (size + valueSize), threshold: matrixThreshold,
        inputs: [queries, keys, values], outputs: elementCount(shape))
    else { return nil }
    let resident: Storage<Float>.Resident = withExtendedLifetime((queries, keys, values)) {
      metal.runRows(
        .attention, inputs: [queries, keys, values].map { $0.storage.buffer(on: metal) },
        outputBytes: elementCount(shape) * MemoryLayout<Float>.stride,
        parameters: [heads, groups, count, total, size / 4, valueSize / 4, causal ? 1 : 0].map {
          UInt32($0)
        }, rows: batch * heads * count)
    }
    return Tensor(shape: shape, storage: Storage(count: elementCount(shape), resident: resident))
  }
}

extension Tensor where Element: FloatingElement {
  /// Moves the values to the GPU and frees the copy in main memory, so that large weights are
  /// held once. Copies of the tensor share the move. It does nothing when the CPU is in use.
  public func keepOnGPU() {
    guard Compute.device != .cpu, Element.self == Float.self || Element.self == Float16.self,
      let metal = MetalBackend.shared
    else { return }
    storage.releaseArray(on: metal)
  }
}

extension Tensor where Element == Float {
  func gpuRMSNormalized(_ weights: Tensor, epsilon: Float) -> Tensor? {
    let width = weights.count
    guard
      let metal = Self.gpu(
        work: count, threshold: elementThreshold, inputs: [self, weights], outputs: count)
    else { return nil }
    let resident: Storage<Float>.Resident = withExtendedLifetime((self, weights)) {
      metal.runRows(
        .rmsNorm, inputs: [storage.buffer(on: metal), weights.storage.buffer(on: metal)],
        outputBytes: count * MemoryLayout<Float>.stride,
        parameters: [UInt32(width), epsilon.bitPattern], rows: count / width)
    }
    return Tensor(shape: shape, storage: Storage(count: count, resident: resident))
  }

  func gpuRotated(cosine: Tensor, sine: Tensor) -> Tensor? {
    guard
      let metal = Self.gpu(
        work: count, threshold: loopThreshold, inputs: [self, cosine, sine], outputs: count)
    else { return nil }
    return Self.queued(
      metal, .rotatePairs, shape: shape, inputs: [self, cosine, sine],
      parameters: [UInt32(cosine.shape[0]), UInt32(cosine.shape[1])], threads: count)
  }
}
