// A progress bar like Python's tqdm.
import Foundation

/// Shows how far a loop has got, how fast it runs and how long is left:
///
///     epoch 2/14  45%|███████████         | 422/938 [00:19<00:23, 21.8 it/s] GPU 96% loss 0.12
///
/// In a terminal the line is redrawn in place. Written to a file or pipe, a new line appears
/// every `logInterval` seconds instead. It goes to standard error, so that a program's results
/// stay clean on standard output. Call `advance` after each step.
public struct ProgressBar {
  private let label: String
  private let total: Int
  private let logInterval: Double
  private let interactive = isatty(STDERR_FILENO) != 0
  private let start = ContinuousClock.now
  private var shown = ContinuousClock.now
  private var done = 0

  public init(_ label: String, total: Int, logInterval: Double = 30) {
    self.label = label
    self.total = max(total, 1)
    self.logInterval = logInterval
  }

  /// Prints a line of results to standard output without leaving the bar's remains in it,
  /// like `tqdm.write`.
  public func log(_ message: String) {
    if interactive { FileHandle.standardError.write(Data("\r\u{1B}[K".utf8)) }
    print(message)
  }

  /// Counts one step. `note` is shown after the bar, such as the loss.
  public mutating func advance(_ note: @autoclosure () -> String = "") {
    done += 1
    let now = ContinuousClock.now
    let finished = done == total
    let wait = interactive ? 0.5 : logInterval
    guard finished || done == 1 || seconds(now - shown) >= wait else { return }
    shown = now
    let elapsed = seconds(now - start)
    let rate = Double(done) / max(elapsed, 1e-9)
    let fraction = min(Double(done) / Double(total), 1)
    let width = 25
    let filled = Int(fraction * Double(width))
    let bar = String(repeating: "█", count: filled) + String(repeating: " ", count: width - filled)
    let speed =
      rate >= 1 ? String(format: "%.1f it/s", rate) : String(format: "%.1f s/it", 1 / rate)
    var line = String(format: "%@ %3d%%|", label, Int(fraction * 100)) + bar
    line += "| \(done)/\(total) [\(clock(elapsed))<\(clock(Double(total - done) / rate)), \(speed)]"
    if let usage = gpuUsage() { line += String(format: " GPU %3d%%", usage) }
    let extra = note()
    if !extra.isEmpty { line += " " + extra }
    // "\u{1B}[K" clears what is left of a longer line drawn before.
    line = interactive ? "\r" + line + "\u{1B}[K" + (finished ? "\n" : "") : line + "\n"
    FileHandle.standardError.write(Data(line.utf8))
  }

  private func seconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) + Double(duration.components.attoseconds) * 1e-18
  }

  private func clock(_ seconds: Double) -> String {
    let s = Int(seconds.rounded())
    return s < 3600
      ? String(format: "%02d:%02d", s / 60, s % 60)
      : String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
  }
}
