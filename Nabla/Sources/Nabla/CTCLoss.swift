// Connectionist temporal classification: the loss for aligning a long sequence of class

import Foundation
// scores with a shorter sequence of labels, with its gradient from the forward and backward
// recursions. It runs on the CPU.

private func logSum(_ a: Double, _ b: Double) -> Double {
  if a == -.infinity { return b }
  if b == -.infinity { return a }
  let (high, low) = a > b ? (a, b) : (b, a)
  return high + Foundation.log1p(Foundation.exp(low - high))
}

/// The loss of each example, and the derivative of their sum with respect to the input.
private func connectionist<E: FloatingElement>(
  _ logProbabilities: Tensor<E>, _ targets: [[Int32]], _ inputLengths: [Int], blank: Int,
  zeroInfinity: Bool, scale: [Double]
) -> (losses: [E], gradient: [E]) {
  let (batch, time, classes) = (
    logProbabilities.shape[0], logProbabilities.shape[1], logProbabilities.shape[2])
  let values = logProbabilities.values
  var losses: [E] = []
  var gradient = [E](repeating: 0, count: values.count)
  for b in 0..<batch {
    // The labels with a blank before, between and after them.
    var labels = [blank]
    for label in targets[b] {
      precondition(
        label >= 0 && label < classes && Int(label) != blank, "bad target label \(label)")
      labels += [Int(label), blank]
    }
    let (steps, states) = (inputLengths[b], labels.count)
    precondition(steps > 0 && steps <= time, "input length \(steps) is outside 1...\(time)")
    func score(_ t: Int, _ s: Int) -> Double { Double(values[(b * time + t) * classes + labels[s]]) }

    // A label may be skipped only if it is a blank between two different labels.
    func canSkip(_ s: Int) -> Bool {
      s >= 2 && labels[s] != blank && labels[s] != labels[s - 2]
    }
    var forward = [Double](repeating: -.infinity, count: steps * states)
    var backward = forward
    forward[0] = score(0, 0)
    if states > 1 { forward[1] = score(0, 1) }
    for t in 1..<max(steps, 1) {
      for s in 0..<states {
        var total = forward[(t - 1) * states + s]
        if s >= 1 { total = logSum(total, forward[(t - 1) * states + s - 1]) }
        if canSkip(s) { total = logSum(total, forward[(t - 1) * states + s - 2]) }
        forward[t * states + s] = total + score(t, s)
      }
    }
    let last = (steps - 1) * states
    let likelihood =
      states > 1 ? logSum(forward[last + states - 1], forward[last + states - 2]) : forward[last]
    guard likelihood > -.infinity else {
      // No alignment fits, for example when there are more labels than time steps.
      losses.append(zeroInfinity ? 0 : .infinity)
      continue
    }
    losses.append(E(-likelihood))

    backward[last + states - 1] = 0
    if states > 1 { backward[last + states - 2] = 0 }
    for t in stride(from: steps - 2, through: 0, by: -1) {
      for s in 0..<states {
        var total = -Double.infinity
        for next in [s, s + 1, s + 2] where next < states {
          if next == s + 2 && !canSkip(next) { continue }
          total = logSum(total, backward[(t + 1) * states + next] + score(t + 1, next))
        }
        backward[t * states + s] = total
      }
    }
    for t in 0..<steps {
      for s in 0..<states {
        let share = forward[t * states + s] + backward[t * states + s] - likelihood
        if share > -.infinity {
          gradient[(b * time + t) * classes + labels[s]] -= E(Foundation.exp(share) * scale[b])
        }
      }
    }
  }
  return (losses, gradient)
}

/// CTC loss for `[batch, time, classes]` log probabilities. `targets[i]` is the label
/// sequence of example `i`; `inputLengths` says how many time steps of each are real. The
/// mean divides each loss by its target length first, as PyTorch does. With `zeroInfinity`,
/// impossible alignments count as zero.
@differentiable(reverse, wrt: logProbabilities)
public func ctcLoss<E: FloatingElement>(
  _ logProbabilities: Tensor<E>, targets: [[Int32]], inputLengths: [Int]? = nil, blank: Int = 0,
  reduction: Reduction = .mean, zeroInfinity: Bool = false
) -> Tensor<E> {
  let lengths = ctcLengths(logProbabilities.shape, targets, inputLengths)
  let scale = ctcScale(targets, reduction)
  let losses = connectionist(
    logProbabilities, targets, lengths, blank: blank, zeroInfinity: zeroInfinity, scale: scale
  ).losses
  if reduction == .none { return Tensor(shape: [losses.count], values: losses) }
  return Tensor(E(zip(losses, scale).reduce(0) { $0 + Double($1.0) * $1.1 }))
}

private func ctcLengths(_ shape: [Int], _ targets: [[Int32]], _ lengths: [Int]?) -> [Int] {
  precondition(
    shape.count == 3 && targets.count == shape[0] && shape[0] > 0,
    "CTC needs [batch, time, classes] and one target per example")
  let result = lengths ?? Array(repeating: shape[1], count: shape[0])
  precondition(result.count == shape[0], "need one input length per example")
  return result
}

private func ctcScale(_ targets: [[Int32]], _ reduction: Reduction) -> [Double] {
  reduction == .mean
    ? targets.map { 1 / Double(max($0.count, 1) * targets.count) }
    : Array(repeating: 1, count: targets.count)
}

@derivative(of: ctcLoss, wrt: logProbabilities)
@usableFromInline
func vjpCTCLoss<E: FloatingElement>(
  _ logProbabilities: Tensor<E>, targets: [[Int32]], inputLengths: [Int]?, blank: Int,
  reduction: Reduction, zeroInfinity: Bool
) -> (value: Tensor<E>, pullback: (Tensor<E>) -> Tensor<E>) {
  let value = ctcLoss(
    logProbabilities, targets: targets, inputLengths: inputLengths, blank: blank,
    reduction: reduction, zeroInfinity: zeroInfinity)
  let shape = logProbabilities.shape
  let lengths = ctcLengths(shape, targets, inputLengths)
  let gradient = connectionist(
    logProbabilities, targets, lengths, blank: blank, zeroInfinity: zeroInfinity,
    scale: ctcScale(targets, reduction)
  ).gradient
  return (value, { v in
    // With no reduction each example has its own weight; otherwise there is one.
    let weights = v.expanded(to: value.shape).values
    let each = shape[1] * shape[2]
    return Tensor(
      shape: shape,
      values: gradient.enumerated().map {
        $0.element * (weights.count == 1 ? weights[0] : weights[$0.offset / each])
      })
  })
}
