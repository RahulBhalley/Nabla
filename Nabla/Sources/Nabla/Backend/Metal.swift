import Foundation
@preconcurrency import Metal

/// Our Metal matrix multiply. Each threadgroup is one SIMD group computing a 16x16 tile of
/// the result from 8x8 pieces. Interior tiles read the buffers directly; pieces that hang
/// over an edge are staged in threadgroup memory with zero padding.
private let shaderSource = """
  #include <metal_stdlib>
  using namespace metal;

  struct Shape { uint rows; uint inner; uint columns; };

  // Loads the 8x8 piece of `source` that starts at (row, column), with zeros outside it.
  static simdgroup_float8x8 load_piece(
      device const float* source, uint rows, uint columns, uint row, uint column,
      threadgroup float* staging, uint thread_index) {
    simdgroup_float8x8 piece;
    if (row + 8 <= rows && column + 8 <= columns) {
      simdgroup_load(piece, source + row * columns + column, columns);
      return piece;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < 64; i += 32) {
      const uint y = row + i / 8;
      const uint x = column + i % 8;
      staging[i] = y < rows && x < columns ? source[y * columns + x] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(piece, staging);
    return piece;
  }

  kernel void matrix_product(
      device const float* a [[buffer(0)]],
      device const float* b [[buffer(1)]],
      device float* c [[buffer(2)]],
      constant Shape& shape [[buffer(3)]],
      uint2 group [[threadgroup_position_in_grid]],
      uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup float staging[64];
    const uint first_row = group.y * 16;
    const uint first_column = group.x * 16;
    simdgroup_float8x8 sum[2][2];
    for (uint y = 0; y < 2; y++)
      for (uint x = 0; x < 2; x++)
        sum[y][x] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < shape.inner; k += 8) {
      simdgroup_float8x8 left[2];
      simdgroup_float8x8 right[2];
      for (uint i = 0; i < 2; i++) {
        left[i] = load_piece(
            a, shape.rows, shape.inner, first_row + 8 * i, k, staging, thread_index);
        right[i] = load_piece(
            b, shape.inner, shape.columns, k, first_column + 8 * i, staging, thread_index);
      }
      for (uint y = 0; y < 2; y++)
        for (uint x = 0; x < 2; x++)
          simdgroup_multiply_accumulate(sum[y][x], left[y], right[x], sum[y][x]);
    }

    for (uint y = 0; y < 2; y++) {
      for (uint x = 0; x < 2; x++) {
        const uint row = first_row + 8 * y;
        const uint column = first_column + 8 * x;
        if (row + 8 <= shape.rows && column + 8 <= shape.columns) {
          simdgroup_store(sum[y][x], c + row * shape.columns + column, shape.columns);
          continue;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(sum[y][x], staging);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_index; i < 64; i += 32) {
          const uint r = row + i / 8;
          const uint q = column + i % 8;
          if (r < shape.rows && q < shape.columns) c[r * shape.columns + q] = staging[i];
        }
      }
    }
  }
  """

/// Elementwise, strided read and reduction kernels. Codes match GPUOperations.swift.
private let elementwiseSource = """
  #include <metal_stdlib>
  using namespace metal;

  kernel void unary(
      device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float v = x[i];
    const float s = as_type<float>(p[1]);
    float r = 0.0f;
    switch (p[0]) {
      case 0: r = -v; break;
      case 1: r = exp(v); break;
      case 2: r = log(v); break;
      case 3: r = sqrt(v); break;
      case 4: r = tanh(v); break;
      case 5: r = v > 0.0f ? v : 0.0f; break;
      case 6: r = 1.0f / (1.0f + exp(-v)); break;
      case 7: r = v * s; break;
      case 8: r = v / s; break;
      case 9: r = pow(v, s); break;
      case 10: r = 1.0f / v; break;
      case 11: r = 1.0f / (2.0f * v); break;
      case 12: r = 1.0f - v * v; break;
      case 13: r = v > 0.0f ? 1.0f : 0.0f; break;
      case 14: r = v * (1.0f - v); break;
      case 15: r = s * pow(v, s - 1.0f); break;
    }
    out[i] = r;
  }

  kernel void binary(
      device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
      device float* out [[buffer(2)]], constant uint* p [[buffer(3)]],
      uint i [[thread_position_in_grid]]) {
    const float x = a[i * p[1]];
    const float y = b[i * p[2]];
    float r = 0.0f;
    switch (p[0]) {
      case 0: r = x + y; break;
      case 1: r = x - y; break;
      case 2: r = x * y; break;
      case 3: r = x / y; break;
      case 4: r = x == y ? 1.0f : 0.0f; break;
    }
    out[i] = r;
  }

  // p: rank, 8 sizes, 8 strides.
  kernel void strided(
      device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint rest = i;
    uint offset = 0;
    for (int axis = int(p[0]) - 1; axis >= 0; axis--) {
      offset += (rest % p[1 + axis]) * p[9 + axis];
      rest /= p[1 + axis];
    }
    out[i] = x[offset];
  }

  // p: size, inner, chunk, chunks, largest. Input [outer, size, inner].
  kernel void reduce(
      device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint size = p[0], inner = p[1], chunk = p[2], chunks = p[3];
    const uint column = i % inner;
    const uint part = (i / inner) % chunks;
    const uint outer = i / (inner * chunks);
    const uint first = part * chunk;
    const uint last = min(first + chunk, size);
    const uint base = outer * size * inner + column;
    float result = p[4] ? x[base + first * inner] : 0.0f;
    for (uint k = p[4] ? first + 1 : first; k < last; k++) {
      const float v = x[base + k * inner];
      if (p[4]) {
        if (v > result || isnan(v)) result = v;
      } else {
        result += v;
      }
    }
    out[i] = result;
  }

  // Window p: batch, h, w, channels, height, width, stride, padding, rows, columns.
  kernel void patches(
      device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint rest = i;
    const uint c = rest % p[3]; rest /= p[3];
    const uint q = rest % p[5]; rest /= p[5];
    const uint r = rest % p[4]; rest /= p[4];
    const uint column = rest % p[9]; rest /= p[9];
    const uint row = rest % p[8];
    const uint b = rest / p[8];
    const int y = int(row * p[6] + r) - int(p[7]);
    const int z = int(column * p[6] + q) - int(p[7]);
    const bool inside = y >= 0 && y < int(p[1]) && z >= 0 && z < int(p[2]);
    out[i] = inside ? x[((b * p[1] + y) * p[2] + z) * p[3] + c] : 0.0f;
  }

  // Each input element gathers from the windows that contain it, so no atomics are needed.
  kernel void unpatches(
      device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
      constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint rest = i;
    const uint c = rest % p[3]; rest /= p[3];
    const int z = int(rest % p[2]) + int(p[7]); rest /= p[2];
    const int y = int(rest % p[1]) + int(p[7]);
    const uint b = rest / p[1];
    float sum = 0.0f;
    for (int r = 0; r < int(p[4]); r++) {
      if ((y - r) < 0 || (y - r) % int(p[6]) != 0) continue;
      const uint row = uint(y - r) / p[6];
      if (row >= p[8]) continue;
      for (int q = 0; q < int(p[5]); q++) {
        if ((z - q) < 0 || (z - q) % int(p[6]) != 0) continue;
        const uint column = uint(z - q) / p[6];
        if (column >= p[9]) continue;
        sum += x[((((b * p[8] + row) * p[9] + column) * p[4] + r) * p[5] + q) * p[3] + c];
      }
    }
    out[i] = sum;
  }
  """

enum MetalKernel: String, CaseIterable {
  case unary, binary, strided, reduce, patches, unpatches
}

/// One serial queue of GPU work. Dispatches are collected into a command buffer and run in
/// order; nothing waits until somebody reads a result.
final class MetalBackend: @unchecked Sendable {
  static let shared = MetalBackend()

  /// Dispatches per command buffer before it is sent to the GPU.
  private static let batchSize = 32
  /// Command buffers the CPU may run ahead by, which bounds the memory held by queued work.
  private static let maximumInFlight = 4

  private let device: MTLDevice
  private let queue: MTLCommandQueue
  private var pipelines: [MetalKernel: MTLComputePipelineState] = [:]
  private let matrixPipeline: MTLComputePipelineState

  // Guarded by `lock`.
  private let lock = NSLock()
  private var commands: MTLCommandBuffer?
  private var encoder: MTLComputeCommandEncoder?
  private var encoded = 0
  private var inFlight: [MTLCommandBuffer] = []

  private init?() {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
    else { return nil }
    // Keep NaN and infinity behaving as they do on the CPU.
    let options = MTLCompileOptions()
    if #available(macOS 15, *) { options.mathMode = .safe } else { options.fastMathEnabled = false }
    do {
      func pipeline(_ library: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
        try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
      }
      let matrix = try device.makeLibrary(source: shaderSource, options: options)
      matrixPipeline = try pipeline(matrix, "matrix_product")
      let elementwise = try device.makeLibrary(source: elementwiseSource, options: options)
      for kernel in MetalKernel.allCases {
        pipelines[kernel] = try pipeline(elementwise, kernel.rawValue)
      }
    } catch {
      preconditionFailure("our Metal shaders failed to compile: \(error)")
    }
    // The matrix kernel assumes 32 wide SIMD groups, which Apple GPUs have.
    guard matrixPipeline.threadExecutionWidth == 32 else { return nil }
    self.device = device
    self.queue = queue
  }

  func makeBuffer(copying bytes: UnsafeRawBufferPointer) -> MTLBuffer {
    guard
      let buffer = device.makeBuffer(
        bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
    else { preconditionFailure("the GPU is out of memory") }
    return buffer
  }

  /// Queues one kernel. Inputs take the first buffer slots, then the output, then parameters.
  func run<Element>(
    _ kernel: MetalKernel, inputs: [MTLBuffer], outputBytes: Int, parameters: [UInt32],
    threads: Int
  ) -> Storage<Element>.Resident {
    let pipeline = pipelines[kernel]!
    return encode(outputBytes: outputBytes) { encoder, output in
      encoder.setComputePipelineState(pipeline)
      for (index, input) in inputs.enumerated() { encoder.setBuffer(input, offset: 0, index: index) }
      encoder.setBuffer(output, offset: 0, index: inputs.count)
      parameters.withUnsafeBytes {
        encoder.setBytes($0.baseAddress!, length: $0.count, index: inputs.count + 1)
      }
      let width = pipeline.maxTotalThreadsPerThreadgroup
      encoder.dispatchThreads(
        MTLSize(width: threads, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: min(width, threads), height: 1, depth: 1))
    }
  }

  func matrixProduct<Element>(
    _ a: MTLBuffer, _ b: MTLBuffer, batches: Int, rows: Int, inner: Int, columns: Int
  ) -> Storage<Element>.Resident {
    encode(outputBytes: batches * rows * columns * 4) { encoder, output in
      encoder.setComputePipelineState(matrixPipeline)
      var shape = (UInt32(rows), UInt32(inner), UInt32(columns))
      encoder.setBytes(&shape, length: 12, index: 3)
      let grid = MTLSize(width: (columns + 15) / 16, height: (rows + 15) / 16, depth: 1)
      let group = MTLSize(width: 32, height: 1, depth: 1)
      for batch in 0..<batches {
        encoder.setBuffer(a, offset: batch * rows * inner * 4, index: 0)
        encoder.setBuffer(b, offset: batch * inner * columns * 4, index: 1)
        encoder.setBuffer(output, offset: batch * rows * columns * 4, index: 2)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
      }
    }
  }

  private func encode<Element>(
    outputBytes: Int, _ body: (MTLComputeCommandEncoder, MTLBuffer) -> Void
  ) -> Storage<Element>.Resident {
    lock.lock()
    defer { lock.unlock() }
    // Command buffers and encoders are autoreleased; drain them as we go.
    return autoreleasepool {
      if commands == nil {
        commands = queue.makeCommandBuffer()
        encoder = commands?.makeComputeCommandEncoder()
      }
      guard let commands, let encoder,
        let output = device.makeBuffer(length: outputBytes, options: .storageModeShared)
      else { preconditionFailure("the GPU is out of memory") }
      body(encoder, output)
      encoded += 1
      if encoded >= Self.batchSize { submit() }
      return Storage<Element>.Resident(buffer: output, pending: commands)
    }
  }

  /// Sends the open command buffer to the GPU. The lock must be held.
  private func submit() {
    guard let commands, let encoder else { return }
    encoder.endEncoding()
    commands.commit()
    inFlight.append(commands)
    self.commands = nil
    self.encoder = nil
    encoded = 0
    while inFlight.count > Self.maximumInFlight { complete(inFlight.removeFirst()) }
  }

  private func complete(_ buffer: MTLCommandBuffer) {
    buffer.waitUntilCompleted()
    precondition(
      buffer.status == .completed, "GPU work failed: \(String(describing: buffer.error))")
  }

  /// Waits for one command buffer, sending it first if it is still open.
  func finish(_ buffer: MTLCommandBuffer) {
    lock.lock()
    if buffer === commands { submit() }
    lock.unlock()
    complete(buffer)
  }

  func synchronize() {
    lock.lock()
    defer { lock.unlock() }
    submit()
    for buffer in inFlight { complete(buffer) }
    inFlight = []
  }
}
