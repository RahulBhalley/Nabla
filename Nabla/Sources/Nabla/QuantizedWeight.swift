import Foundation
@preconcurrency import Metal

/// A weight `[outputs, inputs]` kept as a GGUF file holds it, and read as it is multiplied.
/// Each row is a run of blocks, each with its own scale.
public struct QuantizedWeight: @unchecked Sendable {
  public enum Format: UInt32, Sendable, CaseIterable {
    case f32 = 0
    case f16 = 1
    case q4_0 = 2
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
        for j in 0..<32 { y[j] = half(p + 2 * j) }
      case .bf16:
        for j in 0..<32 {
          y[j] = Float(bitPattern: UInt32(p.loadUnaligned(fromByteOffset: 2 * j, as: UInt16.self)) << 16)
        }
      case .q8_0:
        let d = half(p)
        for j in 0..<32 { y[j] = d * Float(Int8(bitPattern: bytes[2 + j])) }
      case .q4_0:
        let d = half(p)
        for j in 0..<16 {
          y[j] = d * Float(Int(bytes[2 + j] & 15) - 8)
          y[j + 16] = d * Float(Int(bytes[2 + j] >> 4) - 8)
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
          for l in 0..<32 {
            y[64 * group + l] = first.0 * Float(q[l] & 15) - first.1
            y[64 * group + 32 + l] = second.0 * Float(q[l] >> 4) - second.1
          }
        }
      case .q6_K:
        let d = half(p + 208)
        for n in 0..<2 {
          let (low, high) = (bytes + 64 * n, bytes + 128 + 32 * n)
          for l in 0..<32 {
            let values = [
              (low[l] & 15) | ((high[l] & 3) << 4),
              (low[l + 32] & 15) | (((high[l] >> 2) & 3) << 4),
              (low[l] >> 4) | (((high[l] >> 4) & 3) << 4),
              (low[l + 32] >> 4) | (((high[l] >> 6) & 3) << 4),
            ]
            for (i, value) in values.enumerated() {
              let scale = Float(Int8(bitPattern: bytes[192 + 8 * n + l / 16 + 2 * i]))
              y[128 * n + 32 * i + l] = d * scale * Float(Int(value) - 32)
            }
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
      let resident: Storage<Float>.Resident = withExtendedLifetime((x, buffer)) {
        metal.run(
          .quantized, inputs: [x.storage.buffer(on: metal), buffer],
          outputBytes: rows * outputs * MemoryLayout<Float>.stride,
          parameters: [UInt32(rows), UInt32(inputs), UInt32(outputs), format.rawValue, UInt32(rowBytes)],
          threads: outputs * ((rows + 7) / 8), half: false)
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
                  var sum: Float = 0
                  let line = a! + row * inputs
                  var j = 0
                  while j < inputs {
                    let x = UnsafeRawPointer(line + j).loadUnaligned(as: SIMD16<Float>.self)
                    let y = UnsafeRawPointer(w.baseAddress! + j).loadUnaligned(as: SIMD16<Float>.self)
                    sum += (x * y).sum()
                    j += 16
                  }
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
