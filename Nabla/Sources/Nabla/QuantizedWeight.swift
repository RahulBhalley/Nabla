import Foundation
@preconcurrency import Metal

/// A weight `[outputs, inputs]` kept as a GGUF file holds it, and read as it is multiplied.
/// Each row is a run of blocks, each with its own scale.
public struct QuantizedWeight: @unchecked Sendable {
  public enum Format: UInt32, Sendable, CaseIterable {
    case f32 = 0
    case f16 = 1
    case q4_0 = 2
    case q5_0 = 6
    case q8_0 = 8
    case q4_K = 12
    case q6_K = 14
    case bf16 = 30
  }

  public let format: Format
  public let outputs: Int
  public let inputs: Int
  /// One copy, shared by both devices: in GPU memory if there is a GPU.
  private let buffer: MTLBuffer?
  private let array: [UInt8]
  let rowBytes: Int

  /// Weights are grouped 32 to a block, or 256; plain numbers are treated as blocks of 32.
  private static func block(_ format: Format) -> (elements: Int, bytes: Int) {
    let (elements, bytes) = GGUFFile.blocks[format.rawValue]!
    return elements == 1 ? (32, 32 * bytes) : (elements, bytes)
  }

  public init(format: Format, outputs: Int, inputs: Int, data: Data) throws {
    let block = Self.block(format)
    guard outputs > 0, inputs > 0, inputs % block.elements == 0,
      data.count == outputs * (inputs / block.elements) * block.bytes
    else { throw GGUFError.unsupported("a \(outputs)x\(inputs) weight of \(data.count) bytes") }
    (self.format, self.outputs, self.inputs) = (format, outputs, inputs)
    rowBytes = inputs / block.elements * block.bytes
    let bytes = [UInt8](data)
    if let metal = MetalBackend.shared {
      buffer = bytes.withUnsafeBytes { metal.makeBuffer(copying: $0) }
      array = []
    } else {
      buffer = nil
      array = bytes
    }
  }

  private func withBytes<R>(_ body: (UnsafeRawBufferPointer) -> R) -> R {
    if let buffer {
      return withExtendedLifetime(buffer) {
        body(UnsafeRawBufferPointer(start: buffer.contents(), count: outputs * rowBytes))
      }
    }
    return array.withUnsafeBytes(body)
  }

  /// The given rows as numbers, `[rows.count, inputs]`.
  public func rows(_ rows: [Int]) -> [Float] {
    precondition(rows.allSatisfy { $0 >= 0 && $0 < outputs }, "no such row")
    var result = [Float](repeating: 0, count: rows.count * inputs)
    withBytes { bytes in
      result.withUnsafeMutableBufferPointer { out in
        for (i, row) in rows.enumerated() {
          dequantize(bytes.baseAddress! + row * rowBytes, into: out.baseAddress! + i * inputs)
        }
      }
    }
    return result
  }

  /// One row, by llama.cpp's rules.
  private func dequantize(_ row: UnsafeRawPointer, into y: UnsafeMutablePointer<Float>) {
    let block = Self.block(format)
    // The common formats are decoded 16 values at a time.
    func put(_ values: SIMD16<Float>, at index: Int, in y: UnsafeMutablePointer<Float>) {
      UnsafeMutableRawPointer(y + index).storeBytes(of: values, as: SIMD16<Float>.self)
    }
    func bytes16(_ p: UnsafeRawPointer) -> SIMD16<UInt8> { p.loadUnaligned(as: SIMD16<UInt8>.self) }
    func floats(_ values: SIMD16<UInt8>) -> SIMD16<Float> {
      SIMD16<Float>(SIMD16<Int32>(truncatingIfNeeded: values))
    }
    func half(_ p: UnsafeRawPointer) -> Float {
      Float(Float16(bitPattern: p.loadUnaligned(as: UInt16.self)))
    }
    for b in 0..<inputs / block.elements {
      let p = row + b * block.bytes
      let bytes = p.assumingMemoryBound(to: UInt8.self)
      let y = y + b * block.elements
      switch format {
      case .f32:
        for j in 0..<32 { y[j] = p.loadUnaligned(fromByteOffset: 4 * j, as: Float.self) }
      case .f16:
        for j in stride(from: 0, to: 32, by: 16) {
          let halves = (p + 2 * j).loadUnaligned(as: SIMD16<UInt16>.self)
          for l in 0..<16 { y[j + l] = Float(Float16(bitPattern: halves[l])) }
        }
      case .bf16:
        for j in 0..<32 {
          y[j] = Float(bitPattern: UInt32(p.loadUnaligned(fromByteOffset: 2 * j, as: UInt16.self)) << 16)
        }
      case .q8_0:
        let d = half(p)
        for j in stride(from: 0, to: 32, by: 16) {
          let signed = unsafeBitCast(bytes16(p + 2 + j), to: SIMD16<Int8>.self)
          put(d * SIMD16<Float>(SIMD16<Int32>(truncatingIfNeeded: signed)), at: j, in: y)
        }
      case .q4_0:
        let d = half(p)
        let packed = bytes16(p + 2)
        put(d * (floats(packed & 15) - 8), at: 0, in: y)
        put(d * (floats(packed &>> 4) - 8), at: 16, in: y)
      case .q5_0:
        // Four bits of each value are in `q`, the fifth in `high`.
        let d = half(p)
        let high = p.loadUnaligned(fromByteOffset: 2, as: UInt32.self)
        for j in 0..<16 {
          let first = Int(bytes[6 + j] & 15) | Int((high >> j) << 4 & 16)
          let second = Int(bytes[6 + j] >> 4) | Int(high >> (j + 12) & 16)
          y[j] = d * Float(first - 16)
          y[j + 16] = d * Float(second - 16)
        }
      case .q4_K:
        let (d, least) = (half(p), half(p + 2))
        let scales = bytes + 4
        func pair(_ j: Int) -> (Float, Float) {
          if j < 4 { return (d * Float(scales[j] & 63), least * Float(scales[j + 4] & 63)) }
          return (
            d * Float((scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4)),
            least * Float((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)))
        }
        for group in 0..<4 {
          let q = bytes + 16 + 32 * group
          let (first, second) = (pair(2 * group), pair(2 * group + 1))
          for l in stride(from: 0, to: 32, by: 16) {
            let packed = bytes16(UnsafeRawPointer(q + l))
            put(first.0 * floats(packed & 15) - first.1, at: 64 * group + l, in: y)
            put(second.0 * floats(packed &>> 4) - second.1, at: 64 * group + 32 + l, in: y)
          }
        }
      case .q6_K:
        let d = half(p + 208)
        for n in 0..<2 {
          let (low, high) = (bytes + 64 * n, bytes + 128 + 32 * n)
          // Four runs of 32 values, whose top two bits are shared out of `high`.
          for l in stride(from: 0, to: 32, by: 16) {
            let (first, second) = (bytes16(UnsafeRawPointer(low + l)), bytes16(UnsafeRawPointer(low + 32 + l)))
            let top = bytes16(UnsafeRawPointer(high + l))
            let values = (
              (first & 15) | ((top & 3) &<< 4), (second & 15) | (((top &>> 2) & 3) &<< 4),
              (first &>> 4) | (((top &>> 4) & 3) &<< 4), (second &>> 4) | (((top &>> 6) & 3) &<< 4))
            func run(_ value: SIMD16<UInt8>, _ i: Int) {
              let scale = Float(Int8(bitPattern: bytes[192 + 8 * n + l / 16 + 2 * i]))
              put(d * scale * (floats(value) - 32), at: 128 * n + 32 * i + l, in: y)
            }
            run(values.0, 0)
            run(values.1, 1)
            run(values.2, 2)
            run(values.3, 3)
          }
        }
      }
    }
  }

  /// `x`, `[rows, inputs]`, times this weight: `[rows, outputs]`.
  public func multiply(_ x: Tensor<Float>) -> Tensor<Float> {
    precondition(
      x.rank == 2 && x.shape[1] == inputs, "cannot multiply \(x.shape) by \(outputs)x\(inputs)")
    let rows = x.shape[0]
    if Compute.device != .cpu, rows > 0, let metal = MetalBackend.shared, let buffer {
      let parameters = [rows, inputs, outputs, Int(format.rawValue), rowBytes].map { UInt32($0) }
      let items = outputs * ((rows + 7) / 8)
      let bytes = rows * outputs * MemoryLayout<Float>.stride
      let resident: Storage<Float>.Resident = withExtendedLifetime((x, buffer)) {
        let inputs = [x.storage.buffer(on: metal), buffer]
        // A SIMD group for each output pays off until there are enough outputs to fill the GPU.
        return items <= 8192
          ? metal.runRows(
            .quantizedSplit, inputs: inputs, outputBytes: bytes, parameters: parameters, rows: items)
          : metal.run(
            .quantized, inputs: inputs, outputBytes: bytes, parameters: parameters, threads: items,
            half: false)
      }
      return Tensor(shape: [rows, outputs], storage: Storage(count: rows * outputs, resident: resident))
    }
    let values = x.values
    var result = [Float](repeating: 0, count: rows * outputs)
    // Each group of outputs is independent, so the groups run on all cores.
    let groups = Swift.min(64, outputs)
    withBytes { bytes in
      values.withUnsafeBufferPointer { a in
        result.withUnsafeMutableBufferPointer { c in
          nonisolated(unsafe) let (base, a, c) = (bytes.baseAddress!, a.baseAddress, c.baseAddress)
          DispatchQueue.concurrentPerform(iterations: groups) { group in
            var weight = [Float](repeating: 0, count: inputs)
            weight.withUnsafeMutableBufferPointer { w in
              for o in outputs * group / groups..<outputs * (group + 1) / groups {
                dequantize(base + o * rowBytes, into: w.baseAddress!)
                for row in 0..<rows {
                  // Four running totals, added up once at the end.
                  var (s0, s1) = (SIMD16<Float>(), SIMD16<Float>())
                  var (s2, s3) = (SIMD16<Float>(), SIMD16<Float>())
                  let line = UnsafeRawPointer(a! + row * inputs)
                  let weights = UnsafeRawPointer(w.baseAddress!)
                  func product(_ j: Int) -> SIMD16<Float> {
                    line.loadUnaligned(fromByteOffset: 4 * j, as: SIMD16<Float>.self)
                      * weights.loadUnaligned(fromByteOffset: 4 * j, as: SIMD16<Float>.self)
                  }
                  var j = 0
                  while j + 64 <= inputs {
                    s0 += product(j)
                    s1 += product(j + 16)
                    s2 += product(j + 32)
                    s3 += product(j + 48)
                    j += 64
                  }
                  while j < inputs {
                    s0 += product(j)
                    j += 16
                  }
                  let sum = ((s0 + s1) + (s2 + s3)).sum()
                  c![row * outputs + o] = sum
                }
              }
            }
          }
        }
      }
    }
    return Tensor(shape: [rows, outputs], values: result)
  }
}
