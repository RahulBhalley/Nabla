@differentiable(reverse)
public func meanSquaredError<Element: FloatingElement>(
  _ prediction: Tensor<Element>, _ target: Tensor<Element>
) -> Element {
  precondition(
    withoutDerivative(at: prediction.shape) == withoutDerivative(at: target.shape),
    "prediction and target shapes differ")
  let difference = prediction - target
  return (difference * difference).mean().item()
}

/// Mean cross entropy of `[batch, classes]` logits against integer labels.
@differentiable(reverse, wrt: logits)
public func softmaxCrossEntropy<Element: FloatingElement>(
  logits: Tensor<Element>, labels: Tensor<Int32>
) -> Element {
  let shape = withoutDerivative(at: logits.shape)
  precondition(
    shape.count == 2 && labels.shape == [shape[0]] && shape[0] > 0,
    "logits \(shape) need labels of shape [batch], got \(labels.shape)")
  let targets: Tensor<Element> = oneHot(labels, classes: shape[1])
  // Divide as a tensor: generic scalar division has no derivative.
  return ((logits.logSoftmax() * targets).sum() / Element(-shape[0])).item()
}

/// Mean binary cross entropy of logits against targets in 0...1.
@differentiable(reverse, wrt: logits)
public func binaryCrossEntropy<Element: FloatingElement>(
  logits: Tensor<Element>, targets: Tensor<Element>
) -> Element {
  precondition(
    logits.shape == targets.shape && logits.count > 0, "logits and targets shapes differ")
  var total: Element = 0
  for (z, y) in zip(logits.values, targets.values) {
    total += max(z, 0) - z * y + Element.logarithm(1 + Element.exponential(-abs(z)))
  }
  return total / Element(logits.count)
}

@derivative(of: binaryCrossEntropy, wrt: logits)
@usableFromInline
func vjpBinaryCrossEntropy<Element: FloatingElement>(
  logits: Tensor<Element>, targets: Tensor<Element>
) -> (value: Element, pullback: (Element) -> Tensor<Element>) {
  let value = binaryCrossEntropy(logits: logits, targets: targets)
  let count = Element(logits.count)
  return (value, { v in (logits.sigmoid() - targets) * (v / count) })
}

// MARK: - The rest of PyTorch's losses and distances
//
// These return tensors: rank 0 for `.mean` and `.sum`, one value per element (or per
// example) for `.none`. Call `.item()` on a rank 0 result to get the number.

public enum Reduction: Sendable { case none, sum, mean }

extension Tensor where Element: FloatingElement {
  @differentiable(reverse, wrt: self)
  public func reduced(_ reduction: Reduction) -> Tensor {
    switch reduction {
    case .none: return self
    case .sum: return sum()
    case .mean: return mean()
    }
  }
}

private func requireSameShape<E: FloatingElement>(_ a: Tensor<E>, _ b: Tensor<E>) {
  precondition(a.shape == b.shape, "shapes \(a.shape) and \(b.shape) differ")
}

@differentiable(reverse, wrt: (input, target))
public func l1Loss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  return (input - target).abs().reduced(reduction)
}

@differentiable(reverse, wrt: (input, target))
public func mseLoss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  let difference = input - target
  return (difference * difference).reduced(reduction)
}

/// Quadratic within `delta` of the target, linear further away.
@differentiable(reverse, wrt: (input, target))
public func huberLoss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, delta: E = 1, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  precondition(delta > 0, "delta must be positive")
  let size = (input - target).abs()
  let near = size.clamped(max: delta)
  return (near * near * E(0.5) + (size - near) * delta).reduced(reduction)
}

/// Huber loss divided by `beta`. With `beta` 0 it is the L1 loss.
@differentiable(reverse, wrt: (input, target))
public func smoothL1Loss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, beta: E = 1, reduction: Reduction = .mean
) -> Tensor<E> {
  if beta == 0 { return l1Loss(input, target, reduction: reduction) }
  return huberLoss(input, target, delta: beta, reduction: reduction) / beta
}

/// `-weight[label] * logProbabilities[label]` for `[batch, classes]`. Examples labelled
/// `ignoreIndex` count for nothing. The mean is weighted, as in PyTorch.
@differentiable(reverse, wrt: logProbabilities)
public func nllLoss<E: FloatingElement>(
  _ logProbabilities: Tensor<E>, labels: Tensor<Int32>, weight: Tensor<E>? = nil,
  ignoreIndex: Int32 = -100, reduction: Reduction = .mean
) -> Tensor<E> {
  let (columns, weights): ([Int32], Tensor<E>) = withoutDerivative(
    at: pickedTargets(logProbabilities.shape, labels, weight, ignoreIndex))
  let perExample = -(logProbabilities.picked(columns) * weights)
  if reduction == .mean {
    let total: Tensor<E> = withoutDerivative(at: weights.sum())
    return perExample.sum() / total
  }
  return perExample.reduced(reduction)
}

/// The column to pick in each row, -1 for an ignored one, and the weight of each row. Unlike
/// `weightedTargets`, this is one number per row, however many classes there are.
private func pickedTargets<E: FloatingElement>(
  _ shape: [Int], _ labels: Tensor<Int32>, _ weight: Tensor<E>?, _ ignoreIndex: Int32
) -> ([Int32], Tensor<E>) {
  precondition(
    shape.count == 2 && labels.shape == [shape[0]],
    "\(shape) needs labels of shape [batch], got \(labels.shape)")
  let classes = shape[1]
  if let weight { precondition(weight.shape == [classes], "need one weight per class") }
  let classWeights = weight?.values
  var columns = [Int32](repeating: -1, count: shape[0])
  var weights = [E](repeating: 0, count: shape[0])
  for (row, label) in labels.values.enumerated() where label != ignoreIndex {
    precondition(label >= 0 && label < classes, "label \(label) is outside 0..<\(classes)")
    columns[row] = label
    weights[row] = classWeights?[Int(label)] ?? 1
  }
  return (columns, Tensor(shape: [shape[0]], values: weights))
}

/// One row per example with the class weight at the label, or zeros if it is ignored.
private func weightedTargets<E: FloatingElement>(
  _ shape: [Int], _ labels: Tensor<Int32>, _ weight: Tensor<E>?, _ ignoreIndex: Int32
) -> Tensor<E> {
  precondition(
    shape.count == 2 && labels.shape == [shape[0]],
    "\(shape) needs labels of shape [batch], got \(labels.shape)")
  let classes = shape[1]
  if let weight { precondition(weight.shape == [classes], "need one weight per class") }
  let weights = weight?.values
  var values = [E](repeating: 0, count: shape[0] * classes)
  for (row, label) in labels.values.enumerated() where label != ignoreIndex {
    precondition(label >= 0 && label < classes, "label \(label) is outside 0..<\(classes)")
    values[row * classes + Int(label)] = weights?[Int(label)] ?? 1
  }
  return Tensor(shape: shape, values: values)
}

/// Softmax cross entropy of `[batch, classes]` logits. `labelSmoothing` moves that share of
/// each target evenly over all classes.
@differentiable(reverse, wrt: logits)
public func crossEntropyLoss<E: FloatingElement>(
  _ logits: Tensor<E>, labels: Tensor<Int32>, weight: Tensor<E>? = nil,
  ignoreIndex: Int32 = -100, labelSmoothing: E = 0, reduction: Reduction = .mean
) -> Tensor<E> {
  let logProbabilities = logits.logSoftmax()
  let (columns, weights): ([Int32], Tensor<E>) = withoutDerivative(
    at: pickedTargets(logits.shape, labels, weight, ignoreIndex))
  var perExample = -(logProbabilities.picked(columns) * weights)
  if labelSmoothing != 0 {
    let spread: Tensor<E> = withoutDerivative(
      at: smoothingTargets(logits.shape, labels, weight, ignoreIndex))
    let even = -(logProbabilities * spread).sum(axes: [1])
    perExample = perExample * (1 - labelSmoothing) + even * labelSmoothing
  }
  if reduction == .mean {
    let total: Tensor<E> = withoutDerivative(at: weights.sum())
    return perExample.sum() / total
  }
  return perExample.reduced(reduction)
}

private func smoothingTargets<E: FloatingElement>(
  _ shape: [Int], _ labels: Tensor<Int32>, _ weight: Tensor<E>?, _ ignoreIndex: Int32
) -> Tensor<E> {
  let classes = shape[1]
  let weights = weight?.values
  var values: [E] = []
  for label in labels.values {
    for c in 0..<classes {
      values.append(label == ignoreIndex ? 0 : (weights?[c] ?? 1) / E(classes))
    }
  }
  return Tensor(shape: shape, values: values)
}

/// A linear layer and cross entropy in one: `features` `[batch, n]`, `weight` `[n, classes]`.
@differentiable(reverse, wrt: (features, weight))
public func linearCrossEntropyLoss<E: FloatingElement>(
  _ features: Tensor<E>, weight: Tensor<E>, labels: Tensor<Int32>, reduction: Reduction = .mean
) -> Tensor<E> {
  crossEntropyLoss(matmul(features, weight), labels: labels, reduction: reduction)
}

/// Binary cross entropy of probabilities in 0...1. Logarithms are limited to -100.
@differentiable(reverse, wrt: input)
public func bceLoss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, weight: Tensor<E>? = nil,
  reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  let loss = crossEntropyTerms(input, withoutDerivative(at: target))
  if let weight { return (loss * withoutDerivative(at: weight)).reduced(reduction) }
  return loss.reduced(reduction)
}

/// The two logarithms, each at least -100.
private func clampedLogs<E: FloatingElement>(_ input: Tensor<E>) -> (Tensor<E>, Tensor<E>) {
  (input.log().clamped(min: -100), (Tensor<E>(1) - input).log().clamped(min: -100))
}

@differentiable(reverse, wrt: input)
private func crossEntropyTerms<E: FloatingElement>(_ input: Tensor<E>, _ target: Tensor<E>)
  -> Tensor<E>
{
  let (low, high) = clampedLogs(input)
  return -(low * target + high * (Tensor<E>(1) - target))
}

// PyTorch's gradient. Differentiating the logarithms gives 0 times infinity, which is NaN,
// when an input is exactly 0 or 1, as a saturated sigmoid is.
@derivative(of: crossEntropyTerms, wrt: input)
private func vjpCrossEntropyTerms<E: FloatingElement>(_ input: Tensor<E>, _ target: Tensor<E>)
  -> (value: Tensor<E>, pullback: (Tensor<E>) -> Tensor<E>)
{
  let shape = input.shape
  let spread = (input * (Tensor<E>(1) - input)).maximum(Tensor<E>(1e-12))
  let slope = (input - target) / spread
  return (crossEntropyTerms(input, target), { v in v.expanded(to: shape) * slope })
}

/// Binary cross entropy of logits. `positiveWeight` scales the loss where the target is 1.
@differentiable(reverse, wrt: logits)
public func bceWithLogitsLoss<E: FloatingElement>(
  _ logits: Tensor<E>, _ target: Tensor<E>, weight: Tensor<E>? = nil,
  positiveWeight: Tensor<E>? = nil, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(logits, target)
  var positive = -logits.logSigmoid() * target
  if let positiveWeight { positive = positive * withoutDerivative(at: positiveWeight) }
  var loss = positive - (-logits).logSigmoid() * (Tensor<E>(1) - target)
  if let weight { loss = loss * withoutDerivative(at: weight) }
  return loss.reduced(reduction)
}

/// Poisson negative log likelihood. With `logInput` the input is the log of the rate.
/// `full` adds Stirling's approximation of log(target!) for targets above 1.
@differentiable(reverse, wrt: input)
public func poissonNLLLoss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, logInput: Bool = true, full: Bool = false,
  epsilon: E = 1e-8, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  var loss =
    logInput
    ? input.exp() - target * input
    : input - target * (input + withoutDerivative(at: Tensor<E>(epsilon))).log()
  if full { loss = loss + withoutDerivative(at: stirling(target)) }
  return loss.reduced(reduction)
}

private func stirling<E: FloatingElement>(_ target: Tensor<E>) -> Tensor<E> {
  let twoPi = E(2 * Double.pi)
  return Tensor(
    shape: target.shape,
    values: target.values.map {
      $0 <= 1 ? 0 : $0 * E.logarithm($0) - $0 + E(0.5) * E.logarithm(twoPi * $0)
    })
}

/// Gaussian negative log likelihood. `variance` is limited below by `epsilon`.
@differentiable(reverse, wrt: (input, variance))
public func gaussianNLLLoss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, variance: Tensor<E>, full: Bool = false,
  epsilon: E = 1e-6, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  let limited = variance.clamped(min: epsilon)
  let difference = input - target
  var loss = (limited.log() + difference * difference / limited) * E(0.5)
  if full { loss = loss + withoutDerivative(at: Tensor<E>(E(0.5 * 1.8378770664093453))) }
  return loss.reduced(reduction)
}

/// Kullback-Leibler divergence. `input` holds log probabilities; `target` holds
/// probabilities, or log probabilities with `logTarget`. `batchMean` divides the sum by the
/// size of the first axis, which is the mathematical definition.
@differentiable(reverse, wrt: input)
public func klDivLoss<E: FloatingElement>(
  _ input: Tensor<E>, _ target: Tensor<E>, logTarget: Bool = false, batchMean: Bool = false,
  reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  let parts: Tensor<E> = withoutDerivative(at: klParts(target, logTarget))
  let loss = parts - input * withoutDerivative(at: logTarget ? target.exp() : target)
  if batchMean {
    let batch = withoutDerivative(at: E(input.shape.first ?? 1))
    return loss.sum() / batch
  }
  return loss.reduced(reduction)
}

/// target * log(target), taking 0 * log(0) as 0.
private func klParts<E: FloatingElement>(_ target: Tensor<E>, _ logTarget: Bool) -> Tensor<E> {
  Tensor(
    shape: target.shape,
    values: target.values.map {
      logTarget ? E.exponential($0) * $0 : ($0 > 0 ? $0 * E.logarithm($0) : 0)
    })
}

/// `target` 1 wants `first` ranked above `second`; -1 the opposite.
@differentiable(reverse, wrt: (first, second))
public func marginRankingLoss<E: FloatingElement>(
  _ first: Tensor<E>, _ second: Tensor<E>, target: Tensor<E>, margin: E = 0,
  reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(first, second)
  let difference = (first - second) * target
  return (withoutDerivative(at: Tensor<E>(margin)) - difference).relu().reduced(reduction)
}

/// `input` is a distance. `target` 1 pulls it to zero; -1 pushes it past `margin`.
@differentiable(reverse, wrt: input)
public func hingeEmbeddingLoss<E: FloatingElement>(
  _ input: Tensor<E>, target: Tensor<E>, margin: E = 1, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  let similar = withoutDerivative(at: target.isAtLeast(Tensor(0)))
  let different = (withoutDerivative(at: Tensor<E>(margin)) - input).relu()
  return (input * similar + different * (Tensor<E>(1) - similar)).reduced(reduction)
}

/// Two class logistic loss with targets of 1 or -1.
@differentiable(reverse, wrt: input)
public func softMarginLoss<E: FloatingElement>(
  _ input: Tensor<E>, target: Tensor<E>, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  return (-(input * target)).softplus().reduced(reduction)
}

/// Independent yes or no for each of `classes`: `[batch, classes]`, targets 0 or 1.
@differentiable(reverse, wrt: input)
public func multiLabelSoftMarginLoss<E: FloatingElement>(
  _ input: Tensor<E>, target: Tensor<E>, weight: Tensor<E>? = nil, reduction: Reduction = .mean
) -> Tensor<E> {
  requireSameShape(input, target)
  var loss = -(input.logSigmoid() * target + (-input).logSigmoid() * (Tensor<E>(1) - target))
  if let weight { loss = loss * withoutDerivative(at: weight) }
  return loss.mean(axes: [-1]).reduced(reduction)
}

/// Hinge loss pushing each true class above every false one by 1. Each row of `labels`
/// lists the true classes, ending at the first -1.
@differentiable(reverse, wrt: input)
public func multiLabelMarginLoss<E: FloatingElement>(
  _ input: Tensor<E>, labels: Tensor<Int32>, reduction: Reduction = .mean
) -> Tensor<E> {
  precondition(
    input.rank == 2 && labels.shape == input.shape, "need [batch, classes] scores and labels")
  let shape = withoutDerivative(at: input.shape)
  let (batch, classes) = (shape[0], shape[1])
  let truth: Tensor<E> = withoutDerivative(at: trueClasses(labels))
  // pair[b, j, i] = scores[b, i] - scores[b, j] for true class j and false class i.
  let scores = input.reshaped(to: [batch, 1, classes])
  let chosen = input.reshaped(to: [batch, classes, 1])
  let wanted: Tensor<E> = withoutDerivative(
    at: truth.reshaped(to: [batch, classes, 1])
      * (Tensor<E>(1) - truth.reshaped(to: [batch, 1, classes])))
  let hinge = (scores - chosen + Tensor<E>(1)).relu() * wanted
  return (hinge.sum(axes: [1, 2]) / E(classes)).reduced(reduction)
}

private func trueClasses<E: FloatingElement>(_ labels: Tensor<Int32>) -> Tensor<E> {
  let classes = labels.shape[1]
  let values = labels.values
  var result = [E](repeating: 0, count: values.count)
  for row in 0..<labels.shape[0] {
    for k in 0..<classes {
      let label = Int(values[row * classes + k])
      if label < 0 { break }
      precondition(label < classes, "label \(label) is outside 0..<\(classes)")
      result[row * classes + label] = 1
    }
  }
  return Tensor(shape: labels.shape, values: result)
}

/// Multi-class hinge loss for `[batch, classes]` scores.
@differentiable(reverse, wrt: input)
public func multiMarginLoss<E: FloatingElement>(
  _ input: Tensor<E>, labels: Tensor<Int32>, p: Int = 1, margin: E = 1, weight: Tensor<E>? = nil,
  reduction: Reduction = .mean
) -> Tensor<E> {
  precondition(p == 1 || p == 2, "p must be 1 or 2")
  let chosen: Tensor<E> = withoutDerivative(
    at: weightedTargets(input.shape, labels, nil, -100))
  let scale: Tensor<E> = withoutDerivative(
    at: weightedTargets(input.shape, labels, weight, -100).sum(axes: [1], keepDimensions: true))
  let correct = (input * chosen).sum(axes: [1], keepDimensions: true)
  var hinge = (input - correct + withoutDerivative(at: Tensor<E>(margin))).relu()
  if p == 2 { hinge = hinge * hinge }
  let classes = withoutDerivative(at: E(input.shape[1]))
  // The true class itself is not counted.
  let others = hinge * (Tensor<E>(1) - chosen) * scale
  return (others.sum(axes: [1]) / classes).reduced(reduction)
}

/// Cosine similarity along `axis`.
@differentiable(reverse, wrt: (a, b))
public func cosineSimilarity<E: FloatingElement>(
  _ a: Tensor<E>, _ b: Tensor<E>, axis: Int = 1, epsilon: E = 1e-8
) -> Tensor<E> {
  let dot = (a * b).sum(axes: [axis])
  let floor = withoutDerivative(at: Tensor<E>(epsilon * epsilon))
  let first = (a * a).sum(axes: [axis]).maximum(floor).sqrt()
  let second = (b * b).sum(axes: [axis]).maximum(floor).sqrt()
  return dot / (first * second)
}

/// The p-norm of `a - b + epsilon` along the last axis.
@differentiable(reverse, wrt: (a, b))
public func pairwiseDistance<E: FloatingElement>(
  _ a: Tensor<E>, _ b: Tensor<E>, p: E = 2, epsilon: E = 1e-6, keepDimensions: Bool = false
) -> Tensor<E> {
  precondition(p > 0, "p must be positive")
  let difference = (a - b + withoutDerivative(at: Tensor<E>(epsilon))).abs()
  if p == 1 { return difference.sum(axes: [-1], keepDimensions: keepDimensions) }
  if p == 2 {
    return (difference * difference).sum(axes: [-1], keepDimensions: keepDimensions).sqrt()
  }
  return difference.pow(p).sum(axes: [-1], keepDimensions: keepDimensions).pow(1 / p)
}

/// `target` 1 wants the pair similar; -1 wants their similarity below `margin`.
@differentiable(reverse, wrt: (a, b))
public func cosineEmbeddingLoss<E: FloatingElement>(
  _ a: Tensor<E>, _ b: Tensor<E>, target: Tensor<E>, margin: E = 0, reduction: Reduction = .mean
) -> Tensor<E> {
  let similarity = cosineSimilarity(a, b)
  let same = withoutDerivative(at: target.isAtLeast(Tensor(0)))
  let apart = (similarity - withoutDerivative(at: Tensor<E>(margin))).relu()
  let loss = (Tensor<E>(1) - similarity) * same + apart * (Tensor<E>(1) - same)
  return loss.reduced(reduction)
}

/// Wants the anchor closer to the positive than to the negative by `margin`.
@differentiable(reverse, wrt: (positive, negative))
public func tripletLoss<E: FloatingElement>(
  positive: Tensor<E>, negative: Tensor<E>, margin: E = 1, reduction: Reduction = .mean
) -> Tensor<E> {
  (positive - negative + withoutDerivative(at: Tensor<E>(margin))).relu().reduced(reduction)
}

/// `tripletLoss` with p-norm distances. `swap` uses the positive to negative distance when
/// that is the harder case.
@differentiable(reverse, wrt: (anchor, positive, negative))
public func tripletMarginLoss<E: FloatingElement>(
  anchor: Tensor<E>, positive: Tensor<E>, negative: Tensor<E>, margin: E = 1, p: E = 2,
  swap: Bool = false, reduction: Reduction = .mean
) -> Tensor<E> {
  let direct = pairwiseDistance(anchor, negative, p: p)
  let far = swap ? direct.minimum(pairwiseDistance(positive, negative, p: p)) : direct
  return tripletLoss(
    positive: pairwiseDistance(anchor, positive, p: p), negative: far, margin: margin,
    reduction: reduction)
}

/// `tripletMarginLoss` with your own distance.
@differentiable(reverse, wrt: (anchor, positive, negative))
public func tripletMarginWithDistanceLoss<E: FloatingElement>(
  anchor: Tensor<E>, positive: Tensor<E>, negative: Tensor<E>,
  distance: @differentiable(reverse) (Tensor<E>, Tensor<E>) -> Tensor<E>,
  margin: E = 1, swap: Bool = false, reduction: Reduction = .mean
) -> Tensor<E> {
  let direct = distance(anchor, negative)
  let far = swap ? direct.minimum(distance(positive, negative)) : direct
  return tripletLoss(
    positive: distance(anchor, positive), negative: far, margin: margin, reduction: reduction)
}

extension Tensor where Element: FloatingElement {
  /// The identity matrix.
  public static func eye(_ size: Int) -> Tensor {
    var values = [Element](repeating: 0, count: size * size)
    for i in 0..<size { values[i * size + i] = 1 }
    return Tensor(shape: [size, size], values: values)
  }
}
