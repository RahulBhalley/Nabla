// torch.nn's AdaptiveLogSoftmaxWithLoss.

/// A softmax for large vocabularies ordered from common to rare. Classes below the first
/// cutoff are predicted directly; each later range is a cluster with its own, smaller tail.
@Model
public struct AdaptiveLogSoftmax {
  /// The common classes, then one score per cluster.
  public var head: Dense
  public var projections: [Dense]
  public var outputs: [Dense]
  @noDerivative public let cutoffs: [Int]

  public init(
    inputs: Int, classes: Int, cutoffs: [Int], divisor: Double = 4,
    using generator: inout SeededGenerator
  ) {
    precondition(
      !cutoffs.isEmpty && cutoffs.first! > 0 && cutoffs.last! < classes
        && zip(cutoffs, cutoffs.dropFirst()).allSatisfy { $0 < $1 },
      "cutoffs must increase within 1..<\(classes)")
    let bounds = cutoffs + [classes]
    self.cutoffs = bounds
    head = Dense(inputs: inputs, outputs: cutoffs[0] + cutoffs.count, using: &generator)
    var projections: [Dense] = []
    var outputs: [Dense] = []
    for i in 0..<cutoffs.count {
      var size = Double(inputs)
      for _ in 0...i { size /= divisor }
      let width = Swift.max(Int(size), 1)
      projections.append(Dense(inputs: inputs, outputs: width, using: &generator))
      outputs.append(Dense(inputs: width, outputs: bounds[i + 1] - bounds[i], using: &generator))
    }
    self.projections = projections
    self.outputs = outputs
  }

  /// The log probability of every class, `[batch, classes]`.
  @differentiable(reverse)
  public func logProbabilities(_ input: Tensor<Float>) -> Tensor<Float> {
    let all = head(input).logSoftmax()
    let common = withoutDerivative(at: cutoffs[0])
    var result = all.slice(0..<common, axis: 1)
    for cluster in 0..<withoutDerivative(at: projections.count) {
      let within = outputs[cluster](projections[cluster](input)).logSoftmax()
      let share = all.slice(common + cluster..<common + cluster + 1, axis: 1)
      result = result.concatenated(with: within + share, axis: 1)
    }
    return result
  }

  /// The mean negative log probability of `targets`, one class per row of `input`. Only the
  /// clusters that occur among the targets are computed.
  @differentiable(reverse, wrt: (self, input))
  public func loss(_ input: Tensor<Float>, targets: [Int32]) -> Tensor<Float> {
    let batch = withoutDerivative(at: input.shape[0])
    precondition(targets.count == batch && batch > 0, "need one target per row")
    let all = head(input).logSoftmax()
    let columns = withoutDerivative(at: headColumns(targets))
    var picked = all.flattened(from: 0).gathered(columns, shape: [batch])
    for cluster in 0..<withoutDerivative(at: projections.count) {
      picked = picked + tail(cluster, input, targets)
    }
    return -picked.mean()
  }

  private func headColumns(_ targets: [Int32]) -> [Int] {
    let width = cutoffs[0] + cutoffs.count - 1
    return targets.enumerated().map { row, target in
      precondition(target >= 0 && target < cutoffs.last!, "target \(target) is out of range")
      let cluster = cutoffs.firstIndex { Int(target) < $0 }!
      return row * width + (cluster == 0 ? Int(target) : cutoffs[0] + cluster - 1)
    }
  }

  /// For each row whose target is in `cluster`, the log probability within it; else 0.
  @differentiable(reverse, wrt: (self, input))
  private func tail(_ cluster: Int, _ input: Tensor<Float>, _ targets: [Int32]) -> Tensor<Float> {
    let rows = withoutDerivative(at: members(cluster, targets))
    let batch = withoutDerivative(at: targets.count)
    if rows.isEmpty { return withoutDerivative(at: .zeros([batch])) }
    let chosen = input.rows(rows)
    let within = outputs[cluster](projections[cluster](chosen)).logSoftmax()
    let (picks, places) = withoutDerivative(at: tailPicks(cluster, rows, targets))
    return within.flattened(from: 0).gathered(picks, shape: [rows.count])
      .gathered(places, shape: [batch])
  }

  private func members(_ cluster: Int, _ targets: [Int32]) -> [Int32] {
    let range = cutoffs[cluster]..<cutoffs[cluster + 1]
    return targets.indices.filter { range.contains(Int(targets[$0])) }.map { Int32($0) }
  }

  private func tailPicks(_ cluster: Int, _ rows: [Int32], _ targets: [Int32]) -> ([Int], [Int]) {
    let width = cutoffs[cluster + 1] - cutoffs[cluster]
    let picks = rows.enumerated().map { i, row in
      i * width + Int(targets[Int(row)]) - cutoffs[cluster]
    }
    var places = [Int](repeating: -1, count: targets.count)
    for (i, row) in rows.enumerated() { places[Int(row)] = i }
    return (picks, places)
  }

  /// The most likely class of each row.
  public func predict(_ input: Tensor<Float>) -> Tensor<Int32> {
    logProbabilities(input).argmax(axis: -1)
  }
}
