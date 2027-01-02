import Foundation
import Nabla

/// Where the example programs log for TensorBoard: a folder named after the program inside
/// `NABLA_LOGDIR`. Without that variable nothing is logged.
public struct Board {
  private let writer: SummaryWriter?

  public init(_ name: String) throws {
    writer = try ProcessInfo.processInfo.environment["NABLA_LOGDIR"].map {
      try SummaryWriter(logDirectory: URL(filePath: $0).appending(path: name))
    }
  }

  /// Logging must not stop a long run, so a failed write is only reported.
  /// `value` is only computed when logging is on, since reading it waits for the GPU.
  public func scalar(_ tag: String, _ value: @autoclosure () -> Float, step: Int) {
    guard let writer else { return }
    do { try writer.addScalar(tag, value(), step: step) } catch { report(error) }
  }

  public func histogram(_ tag: String, _ values: Tensor<Float>, step: Int) {
    do { try writer?.addHistogram(tag, values, step: step) } catch { report(error) }
  }

  public func image(_ tag: String, _ image: Tensor<Float>, step: Int) {
    do { try writer?.addImage(tag, image, step: step) } catch { report(error) }
  }

  private func report(_ error: Error) {
    FileHandle.standardError.write(Data("TensorBoard log: \(error)\n".utf8))
  }
}
