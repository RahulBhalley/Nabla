import Foundation

/// Where matrix products run.
public enum Device: String, Sendable {
  /// The GPU for large `Float` products when there is one, otherwise the CPU.
  case automatic
  case cpu
  /// Every `Float` product on the GPU. `Double` has no GPU support and stays on the CPU.
  case gpu
}

public enum Compute {
  /// The device for the current task. Change it for a block of code with
  /// `Compute.$device.withValue(.gpu) { ... }`, or for a run with `NABLA_DEVICE`.
  @TaskLocal public static var device: Device = fromEnvironment

  private static let fromEnvironment: Device = {
    guard let name = ProcessInfo.processInfo.environment["NABLA_DEVICE"] else { return .automatic }
    guard let device = Device(rawValue: name) else {
      preconditionFailure("NABLA_DEVICE must be automatic, cpu or gpu, not '\(name)'")
    }
    return device
  }()

  public static var isGPUAvailable: Bool { MetalBackend.shared != nil }
}

/// In `.automatic`, products with at least this many multiply-adds go to the GPU. Measured
/// with NablaBench: the CPU kernel is as fast or faster below this.
let gpuWork = 500_000_000

extension Float {
  public static func matrixProduct(
    _ left: [Float], _ right: [Float], batches: Int, rows: Int, inner: Int, columns: Int
  ) -> [Float] {
    let device = Compute.device
    let empty = batches * rows * inner * columns == 0
    let useGPU =
      !empty
      && (device == .gpu
        || (device == .automatic && rows * inner * columns >= gpuWork
          && MetalBackend.shared != nil))
    guard useGPU else {
      return cpuMatrixProduct(
        left, right, batches: batches, rows: rows, inner: inner, columns: columns)
    }
    guard let metal = MetalBackend.shared else { preconditionFailure("there is no Metal GPU") }
    return metal.matrixProduct(
      left, right, batches: batches, rows: rows, inner: inner, columns: columns)
  }
}

extension Double {
  public static func matrixProduct(
    _ left: [Double], _ right: [Double], batches: Int, rows: Int, inner: Int, columns: Int
  ) -> [Double] {
    cpuMatrixProduct(left, right, batches: batches, rows: rows, inner: inner, columns: columns)
  }
}
