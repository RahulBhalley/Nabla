@preconcurrency import Metal
import os

/// A tensor's elements, in main memory, on the GPU, or both. The contents never change once
/// created: each copy is a cache of the same values, so tensors can share a storage freely.
final class Storage<Element: TensorElement>: @unchecked Sendable {
  /// A buffer, and the command buffer that is still filling it, if any.
  struct Resident: @unchecked Sendable {
    let buffer: MTLBuffer
    var pending: MTLCommandBuffer?
  }

  private struct State: @unchecked Sendable {
    var array: [Element]?
    var resident: Resident?
  }

  let count: Int
  private let state: OSAllocatedUnfairLock<State>

  init(_ array: [Element]) {
    count = array.count
    state = OSAllocatedUnfairLock(initialState: State(array: array))
  }

  /// Values that exist only on the GPU so far.
  init(count: Int, resident: Resident) {
    self.count = count
    state = OSAllocatedUnfairLock(initialState: State(resident: resident))
  }

  deinit {
    let buffer = state.withLock { $0.resident?.buffer }
    if let buffer { MetalBackend.shared?.recycle(buffer) }
  }

  var isOnlyOnGPU: Bool { state.withLock { $0.array == nil } }

  /// Uploads if needed and gives up the copy in main memory, which is read back if asked for.
  func releaseArray(on metal: MetalBackend) {
    guard count > 0 else { return }
    _ = buffer(on: metal)
    state.withLock { $0.array = nil }
  }

  /// The values in main memory, waiting for the GPU if it is still computing them.
  var array: [Element] {
    state.withLock { state in
      if let array = state.array { return array }
      let resident = state.resident!
      if let pending = resident.pending { MetalBackend.shared!.finish(pending) }
      state.resident!.pending = nil
      // `contents()` autoreleases the buffer. A command line program has no run loop to drain
      // the pool, so without this every buffer that was read would be kept forever.
      let array = autoreleasepool {
        let pointer = resident.buffer.contents().bindMemory(to: Element.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
      }
      state.array = array
      return array
    }
  }

  /// The GPU copy, uploading first if needed. Not for empty storage.
  func buffer(on metal: MetalBackend) -> MTLBuffer {
    state.withLock { state in
      if let resident = state.resident { return resident.buffer }
      let buffer = state.array!.withUnsafeBytes { metal.makeBuffer(copying: $0) }
      state.resident = Resident(buffer: buffer)
      return buffer
    }
  }
}
