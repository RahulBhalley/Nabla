import Foundation

/// The training examples run on the GPU unless `NABLA_DEVICE` says otherwise: on Apple GPUs
/// that is faster for them than the library's `automatic` choice, which moves small operations
/// to the CPU and makes the two wait for each other. Call this before any tensor operation.
public func useGPUByDefault() {
  setenv("NABLA_DEVICE", "gpu", 0)
}
