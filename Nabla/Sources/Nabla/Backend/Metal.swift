import Metal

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

/// Metal objects are safe to use from several threads; encoders are made per call.
final class MetalBackend: @unchecked Sendable {
  static let shared = MetalBackend()

  private let device: MTLDevice
  private let queue: MTLCommandQueue
  private let pipeline: MTLComputePipelineState

  private init?() {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
    else { return nil }
    do {
      let library = try device.makeLibrary(source: shaderSource, options: nil)
      guard let function = library.makeFunction(name: "matrix_product") else { return nil }
      let pipeline = try device.makeComputePipelineState(function: function)
      // The kernel assumes 32 wide SIMD groups, which Apple GPUs have.
      guard pipeline.threadExecutionWidth == 32 else { return nil }
      self.pipeline = pipeline
    } catch {
      preconditionFailure("our Metal shader failed to compile: \(error)")
    }
    self.device = device
    self.queue = queue
  }

  func matrixProduct(
    _ left: [Float], _ right: [Float], batches: Int, rows: Int, inner: Int, columns: Int
  ) -> [Float] {
    let count = batches * rows * columns
    // Command buffers and Metal buffers are autoreleased; free them per call.
    return autoreleasepool {
      guard let a = buffer(left), let b = buffer(right),
        let c = device.makeBuffer(length: count * 4, options: .storageModeShared),
        let commands = queue.makeCommandBuffer(),
        let encoder = commands.makeComputeCommandEncoder()
      else { preconditionFailure("the GPU is out of memory") }

      encoder.setComputePipelineState(pipeline)
      var shape = (UInt32(rows), UInt32(inner), UInt32(columns))
      encoder.setBytes(&shape, length: 12, index: 3)
      let grid = MTLSize(width: (columns + 15) / 16, height: (rows + 15) / 16, depth: 1)
      let group = MTLSize(width: 32, height: 1, depth: 1)
      for batch in 0..<batches {
        encoder.setBuffer(a, offset: batch * rows * inner * 4, index: 0)
        encoder.setBuffer(b, offset: batch * inner * columns * 4, index: 1)
        encoder.setBuffer(c, offset: batch * rows * columns * 4, index: 2)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
      }
      encoder.endEncoding()
      commands.commit()
      commands.waitUntilCompleted()
      precondition(
        commands.status == .completed, "GPU work failed: \(String(describing: commands.error))")
      let output = c.contents().bindMemory(to: Float.self, capacity: count)
      return Array(UnsafeBufferPointer(start: output, count: count))
    }
  }

  private func buffer(_ values: [Float]) -> MTLBuffer? {
    values.withUnsafeBytes {
      device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
    }
  }
}
