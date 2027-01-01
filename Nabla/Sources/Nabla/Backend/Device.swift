import Foundation

/// Where matrix products run.
public enum Device: String, Sendable {
  /// The GPU for large `Float` operations and for data already there, otherwise the CPU.
  case automatic
  case cpu
  /// Every supported `Float` operation on the GPU. `Double` stays on the CPU.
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

  /// Waits until all queued GPU work has finished. Reading values already waits for what
  /// it needs; this is for timing.
  public static func synchronize() { MetalBackend.shared?.synchronize() }
}

extension Float {
  public static func matrixProduct(
    _ left: [Float], _ right: [Float], batches: Int, rows: Int, inner: Int, columns: Int
  ) -> [Float] {
    cpuMatrixProduct(left, right, batches: batches, rows: rows, inner: inner, columns: columns)
  }
}

extension Double {
  public static func matrixProduct(
    _ left: [Double], _ right: [Double], batches: Int, rows: Int, inner: Int, columns: Int
  ) -> [Double] {
    cpuMatrixProduct(left, right, batches: batches, rows: rows, inner: inner, columns: columns)
  }
}
