import Darwin
import Nabla
import Testing

typealias D = Tensor<Double>

private func sig(_ x: Double) -> Double { 1 / (1 + exp(-x)) }
private func softplusValue(_ x: Double) -> Double { log1p(exp(-Swift.abs(x))) + max(x, 0) }

/// Inputs away from every kink, so that finite differences are valid.
private let points: [Double] = [-25, -8, -3.5, -1.7, -0.8, -0.3, -0.04, 0.07, 0.4, 0.9, 1.6, 3.2, 7, 25]

private struct Case: Sendable, CustomTestStringConvertible {
  let activation: Activation
  let expected: @Sendable (Double) -> Double
  var testDescription: String { "\(activation)" }
  init(_ activation: Activation, _ expected: @escaping @Sendable (Double) -> Double) {
    self.activation = activation
    self.expected = expected
  }
}

private let cases: [Case] = [
  Case(.relu6) { min(max($0, 0), 6) },
  Case(.leakyRelu()) { $0 > 0 ? $0 : 0.01 * $0 },
  Case(.elu(alpha: 0.5)) { $0 > 0 ? $0 : 0.5 * (exp($0) - 1) },
  Case(.selu) {
    1.0507009873554805 * ($0 > 0 ? $0 : 1.6732632423543772 * (exp($0) - 1))
  },
  Case(.celu(alpha: 0.5)) { max(0, $0) + min(0, 0.5 * (exp($0 / 0.5) - 1)) },
  Case(.gelu()) { $0 * 0.5 * (1 + erf($0 / 2.0.squareRoot())) },
  Case(.gelu(approximate: true)) {
    $0 * 0.5 * (1 + tanh((2 / Double.pi).squareRoot() * ($0 + 0.044715 * $0 * $0 * $0)))
  },
  Case(.silu) { $0 * sig($0) },
  Case(.mish) { $0 * tanh(softplusValue($0)) },
  Case(.softplus()) { softplusValue($0) },
  Case(.softplus(beta: 2, threshold: 20)) { $0 * 2 >= 20 ? $0 : softplusValue(2 * $0) / 2 },
  Case(.logSigmoid) { -softplusValue(-$0) },
  Case(.softsign) { $0 / (1 + Swift.abs($0)) },
  Case(.tanhShrink) { $0 - tanh($0) },
  Case(.hardTanh()) { min(max($0, -1), 1) },
  Case(.hardSigmoid) { min(max($0 / 6 + 0.5, 0), 1) },
  Case(.hardSwish) { $0 * min(max($0 / 6 + 0.5, 0), 1) },
  Case(.hardShrink()) { Swift.abs($0) > 0.5 ? $0 : 0 },
  Case(.softShrink()) { $0 > 0.5 ? $0 - 0.5 : ($0 < -0.5 ? $0 + 0.5 : 0) },
  Case(.threshold(0.1, value: 20)) { $0 > 0.1 ? $0 : 20 },
]

/// The generic method behind each `Activation` case, which works in `Double`.
private func apply(_ activation: Activation, _ x: D) -> D {
  switch activation {
  case .relu6: return x.relu6()
  case .leakyRelu: return x.leakyRelu()
  case .elu: return x.elu(alpha: 0.5)
  case .selu: return x.selu()
  case .celu: return x.celu(alpha: 0.5)
  case .gelu(let approximate): return x.gelu(approximate: approximate)
  case .silu: return x.silu()
  case .mish: return x.mish()
  case .softplus(let beta, _): return beta == 1 ? x.softplus() : x.softplus(beta: 2)
  case .logSigmoid: return x.logSigmoid()
  case .softsign: return x.softsign()
  case .tanhShrink: return x.tanhShrink()
  case .hardTanh: return x.hardTanh()
  case .hardSigmoid: return x.hardSigmoid()
  case .hardSwish: return x.hardSwish()
  case .hardShrink: return x.hardShrink()
  case .softShrink: return x.softShrink()
  case .threshold: return x.thresholded(0.1, value: 20)
  default: fatalError("not covered")
  }
}

private func expectNear(
  _ got: [Float], _ want: [Double], _ tolerance: Double, _ label: String,
  sourceLocation: SourceLocation = #_sourceLocation
) {
  #expect(got.count == want.count, "\(label)", sourceLocation: sourceLocation)
  for (x, y) in zip(got, want) where !(Swift.abs(Double(x) - y) <= tolerance * max(1, Swift.abs(y))) {
    Issue.record("\(label): \(got) is not \(want)", sourceLocation: sourceLocation)
    return
  }
}

@Suite struct ActivationTests {
  @Test(arguments: cases)
  private func matchesFormulaAndFiniteDifferences(c: Case) {
    let x = D(shape: [points.count], values: points)
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      Compute.$device.withValue(device) {
        let floats = Tensor<Float>(shape: [points.count], values: points.map { Float($0) })
        // Float rounds 0.01 and friends, so compare a little loosely.
        expectNear(c.activation(floats).values, points.map(c.expected), 2e-5, "\(c) \(device)")
        let slope = points.map { (c.expected($0 + 1e-6) - c.expected($0 - 1e-6)) / 2e-6 }
        let analytic = gradient(at: floats) { c.activation($0).sum().item() }
        expectNear(analytic.values, slope, 1e-4, "gradient of \(c) \(device)")
      }
    }
    checkGradient(x) { apply(c.activation, $0) }
  }

  @Test func largeInputsDoNotBecomeNaN() {
    let values: [Float] = [-.infinity, -1e30, -1000, -90, -20.5, 20.5, 90, 1000, 1e30, .infinity]
    let x = Tensor<Float>(shape: [values.count], values: values)
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      Compute.$device.withValue(device) {
        let signs: [Float] = values.map { $0 < 0 ? -1 : 1 }
        #expect(x.tanh().values == signs, "\(device) \(x.tanh().values)")
        #expect(!x.sigmoid().values.contains { $0.isNaN }, "\(device)")
        #expect(x.erf().values == signs, "\(device) \(x.erf().values)")
        #expect(!x.softplus().values.contains { $0.isNaN }, "\(device)")
        #expect(!x.exp().values.contains { $0.isNaN }, "\(device)")
        for activation in [Activation.gelu(), .silu, .mish, .logSigmoid] {
          let finite = Tensor<Float>(shape: [4], values: [-1000, -90, 90, 1000])
          #expect(!activation(finite).values.contains { $0.isNaN }, "\(activation) \(device)")
        }
      }
    }
  }

  @Test func errorFunctionIsAccurateOnBothDevices() {
    let values = stride(from: -5.0, through: 5.0, by: 0.01).map { Float($0) }
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      let got = Compute.$device.withValue(device) {
        Tensor(shape: [values.count], values: values).erf().values
      }
      let worst = zip(got, values).map { Swift.abs($0 - erff($1)) }.max()!
      #expect(worst < 1e-6, "\(device) \(worst)")
    }
  }

  @Test func maximumMinimumAndClamp() {
    let a = random([3, 4])
    let b = random([4], seed: 2)
    checkGradient(a, b) { $0.maximum($1) }
    checkGradient(a, b) { $0.minimum($1) }
    checkGradient(a) { $0.clamped(min: -0.5, max: 0.5) }
    checkGradient(a) { $0.abs() }
    checkGradient(a) { $0.erf() }
    let n = Tensor<Float>(shape: [3], values: [.nan, 1, -1])
    for device in [Device.cpu, .gpu] where device == .cpu || Compute.isGPUAvailable {
      Compute.$device.withValue(device) {
        let high = n.maximum(Tensor(0)).values
        #expect(high[0].isNaN && high[1] == 1 && high[2] == 0, "\(device) \(high)")
      }
    }
  }

  @Test func gluSoftmaxAndLayers() {
    checkGradient(random([2, 6])) { $0.glu() }
    checkGradient(random([4, 3])) { $0.glu(axis: 0) }
    checkGradient(random([2, 3])) { $0.softmin() }
    let x = Tensor<Float>(shape: [1, 2], values: [0, 0])
    #expect(ActivationLayer(.softmax)(x).values.allSatisfy { Swift.abs($0 - 0.5) < 1e-6 })
    #expect(Activation.glu(Tensor<Float>(shape: [1, 2], values: [3, 0])).values == [1.5])
    var generator = SeededGenerator(seed: 1)
    let model = Sequential(
      Dense(inputs: 2, outputs: 4, activation: .gelu(), using: &generator), ActivationLayer(.mish))
    #expect(model(x).shape == [1, 4])
  }

  @Test func learnedAndRandomSlopes() {
    let x = Tensor<Float>(shape: [2, 2], values: [-2, 3, -4, 5])
    let prelu = PReLU(channels: 2, initialSlope: 0.5)
    #expect(prelu(x).values == [-1, 3, -2, 5])
    let g = gradient(at: prelu) { $0(x).sum().item() }
    #expect(g.slope.values == [-6, 0])

    let rrelu = RReLU(lower: 0.1, upper: 0.3, seed: 4)
    expectNear(rrelu(x).values, [-0.4, 3, -0.8, 5], 1e-6, "inference")
    let trained = rrelu(x, mode: .training).values
    #expect(trained[0] <= -0.2 && trained[0] >= -0.6 && trained[1] == 3)
    let many = Tensor<Float>(shape: [1000], repeating: -1)
    let out = rrelu(many, mode: .training).values
    #expect(out.min()! >= -0.3 && out.max()! <= -0.1 && out.min()! < -0.25 && out.max()! > -0.15)
  }
}

@Suite struct FullLossTests {
  let x = random([3, 4], seed: 1)
  let y = random([3, 4], seed: 2)
  let positive = random([3, 4], seed: 3, low: 0.1, high: 0.9)
  let signs = D(shape: [3, 4], values: [1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1])
  let labels = Tensor<Int32>(shape: [3], values: [2, 0, 3])

  private func close(
    _ got: D, _ want: Double, _ label: String, sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(got.shape == [], "\(label)", sourceLocation: sourceLocation)
    #expect(
      Swift.abs(got.item() - want) < 1e-9, "\(label): \(got.item()) is not \(want)",
      sourceLocation: sourceLocation)
  }

  private func mean(_ body: (Double, Double) -> Double, _ a: D, _ b: D) -> Double {
    zip(a.values, b.values).map(body).reduce(0, +) / Double(a.count)
  }

  @Test func regressionLosses() {
    close(l1Loss(x, y), mean({ Swift.abs($0 - $1) }, x, y), "l1")
    close(mseLoss(x, y), mean({ ($0 - $1) * ($0 - $1) }, x, y), "mse")
    close(
      huberLoss(x, y, delta: 0.5),
      mean(
        {
          let d = Swift.abs($0 - $1)
          return d < 0.5 ? 0.5 * d * d : 0.5 * (d - 0.25)
        }, x, y), "huber")
    close(
      smoothL1Loss(x, y, beta: 0.5),
      mean(
        {
          let d = Swift.abs($0 - $1)
          return d < 0.5 ? 0.5 * d * d / 0.5 : d - 0.25
        }, x, y), "smooth l1")
    close(smoothL1Loss(x, y, beta: 0), l1Loss(x, y).item(), "smooth l1 with beta 0")
    #expect(l1Loss(x, y, reduction: .none).shape == [3, 4])
    close(l1Loss(x, y, reduction: .sum), l1Loss(x, y).item() * 12, "sum")

    checkGradient(x, y) { l1Loss($0, $1) }
    checkGradient(x, y) { mseLoss($0, $1, reduction: .none) }
    checkGradient(x, y) { huberLoss($0, $1, delta: 0.5) }
    checkGradient(x, y) { smoothL1Loss($0, $1, beta: 0.5, reduction: .sum) }
  }

  @Test func likelihoodLosses() {
    let (y, positive) = (y, positive)
    close(
      poissonNLLLoss(x, positive), mean({ exp($0) - $1 * $0 }, x, positive), "poisson log input")
    close(
      poissonNLLLoss(positive, positive, logInput: false),
      mean({ $0 - $1 * log($0 + 1e-8) }, positive, positive), "poisson")
    let counts = D(shape: [2], values: [1, 5])
    let stirling = 5 * log(5.0) - 5 + 0.5 * log(2 * Double.pi * 5)
    close(
      poissonNLLLoss(D.zeros([2]), counts, full: true, reduction: .sum), 2 + stirling,
      "poisson full")
    close(
      gaussianNLLLoss(x, y, variance: positive),
      zip(zip(x.values, y.values), positive.values).map {
        0.5 * (log($1) + ($0.0 - $0.1) * ($0.0 - $0.1) / $1)
      }.reduce(0, +) / 12, "gaussian")
    close(
      klDivLoss(x, positive, reduction: .sum),
      zip(x.values, positive.values).map { $1 * (log($1) - $0) }.reduce(0, +), "kl")
    close(
      klDivLoss(x, positive, batchMean: true),
      klDivLoss(x, positive, reduction: .sum).item() / 3, "kl batch mean")
    close(
      klDivLoss(x, positive.log(), logTarget: true), klDivLoss(x, positive).item(), "kl log target")
    #expect(klDivLoss(x, D.zeros([3, 4])).item() == 0)

    checkGradient(x) { poissonNLLLoss($0, positive) }
    checkGradient(positive) { poissonNLLLoss($0, positive, logInput: false) }
    checkGradient(x, positive) { gaussianNLLLoss($0, y, variance: $1, full: true) }
    checkGradient(x) { klDivLoss($0, positive, batchMean: true) }
  }

  @Test func classificationLosses() {
    let (y, signs, labels, positive) = (y, signs, labels, positive)
    let logs = x.logSoftmax()
    let picked = [logs[0, 2], logs[1, 0], logs[2, 3]]
    close(nllLoss(logs, labels: labels), -picked.reduce(0, +) / 3, "nll")
    close(crossEntropyLoss(x, labels: labels), -picked.reduce(0, +) / 3, "cross entropy")
    #expect(
      Swift.abs(
        crossEntropyLoss(x, labels: labels).item() - softmaxCrossEntropy(logits: x, labels: labels))
        < 1e-12)

    let weight = D(shape: [4], values: [1, 2, 3, 4])
    close(
      crossEntropyLoss(x, labels: labels, weight: weight),
      -(3 * picked[0] + 1 * picked[1] + 4 * picked[2]) / 8, "weighted")
    let ignoring = Tensor<Int32>(shape: [3], values: [2, -100, 3])
    close(
      crossEntropyLoss(x, labels: ignoring), -(picked[0] + picked[2]) / 2, "ignored")
    let even = (0..<3).map { row in (0..<4).map { logs[row, $0] }.reduce(0, +) / 4 }
    close(
      crossEntropyLoss(x, labels: labels, labelSmoothing: 0.2),
      -(0.8 * picked.reduce(0, +) + 0.2 * even.reduce(0, +)) / 3, "smoothed")
    close(
      linearCrossEntropyLoss(x, weight: D.eye(4), labels: labels), -picked.reduce(0, +) / 3,
      "linear")

    let targets = D(shape: [3, 4], values: signs.values.map { $0 > 0 ? 1 : 0 })
    let bce = mean({ -($1 * log($0) + (1 - $1) * log(1 - $0)) }, positive, targets)
    close(bceLoss(positive, targets), bce, "bce")
    close(bceWithLogitsLoss((positive / (D(1) - positive)).log(), targets), bce, "bce logits")
    close(
      bceWithLogitsLoss(x, targets, positiveWeight: D(shape: [4], values: [2, 2, 2, 2])),
      mean({ -(2 * $1 * log(sig($0)) + (1 - $1) * log(1 - sig($0))) }, x, targets), "pos weight")
    #expect(bceLoss(D(shape: [1], values: [0]), D(shape: [1], values: [1])).item() == 100)
    close(softMarginLoss(x, target: signs), mean({ log(1 + exp(-$0 * $1)) }, x, signs), "soft")
    close(
      multiLabelSoftMarginLoss(x, target: targets),
      mean({ -($1 * log(sig($0)) + (1 - $1) * log(1 - sig($0))) }, x, targets), "multi label")

    let lists = Tensor<Int32>(shape: [3, 4], values: [2, -1, -1, -1, 0, 3, -1, 1, 1, 2, 3, -1])
    let truth = [[2], [0, 3], [1, 2, 3]]
    var margin = 0.0
    for row in 0..<3 {
      for j in truth[row] {
        for i in 0..<4 where !truth[row].contains(i) {
          margin += max(0, 1 - (x[row, j] - x[row, i])) / 4
        }
      }
    }
    close(multiLabelMarginLoss(x, labels: lists), margin / 3, "multi label margin")
    var multi = 0.0
    for (row, label) in [2, 0, 3].enumerated() {
      for i in 0..<4 where i != label {
        multi += weight[label] * pow(max(0, 1 - x[row, label] + x[row, i]), 2) / 4
      }
    }
    close(multiMarginLoss(x, labels: labels, p: 2, weight: weight), multi / 3, "multi margin")

    checkGradient(x) { nllLoss($0, labels: labels, weight: weight) }
    checkGradient(x) {
      crossEntropyLoss($0, labels: ignoring, weight: weight, labelSmoothing: 0.1)
    }
    checkGradient(x) { crossEntropyLoss($0, labels: labels, reduction: .none) }
    checkGradient(x, y) { linearCrossEntropyLoss($0, weight: $1.transposed(), labels: Tensor(shape: [3], values: [0, 1, 2])) }
    checkGradient(positive) { bceLoss($0, targets) }
    checkGradient(x) { bceWithLogitsLoss($0, targets, positiveWeight: weight) }
    checkGradient(x) { softMarginLoss($0, target: signs) }
    checkGradient(x) { multiLabelSoftMarginLoss($0, target: targets, weight: weight) }
    checkGradient(x) { multiLabelMarginLoss($0, labels: lists) }
    checkGradient(x) { multiMarginLoss($0, labels: labels, weight: weight) }
  }

  @Test func rankingAndDistances() {
    let (x, y, signs) = (x, y, signs)
    let z = random([3, 4], seed: 7)
    close(
      marginRankingLoss(x, y, target: signs, margin: 0.2),
      zip(zip(x.values, y.values), signs.values).map { max(0, -$1 * ($0.0 - $0.1) + 0.2) }
        .reduce(0, +) / 12, "ranking")
    close(
      hingeEmbeddingLoss(x, target: signs),
      mean({ $1 == 1 ? $0 : max(0, 1 - $0) }, x, signs), "hinge")
    func row(_ t: D, _ r: Int) -> [Double] { (0..<4).map { t[r, $0] } }
    func dot(_ a: [Double], _ b: [Double]) -> Double { zip(a, b).map(*).reduce(0, +) }
    let cosines = (0..<3).map { r in
      dot(row(x, r), row(y, r)) / (dot(row(x, r), row(x, r)) * dot(row(y, r), row(y, r))).squareRoot()
    }
    let similarity = cosineSimilarity(x, y)
    #expect(zip(similarity.values, cosines).allSatisfy { Swift.abs($0 - $1) < 1e-12 })
    func distance(_ a: D, _ b: D, _ r: Int, _ p: Double) -> Double {
      pow(zip(row(a, r), row(b, r)).map { pow(Swift.abs($0 - $1 + 1e-6), p) }.reduce(0, +), 1 / p)
    }
    for p in [1.0, 2.0, 3.0] {
      let got = pairwiseDistance(x, y, p: p)
      #expect((0..<3).allSatisfy { Swift.abs(got[$0] - distance(x, y, $0, p)) < 1e-9 }, "p \(p)")
    }
    let targets = D(shape: [3], values: [1, -1, -1])
    close(
      cosineEmbeddingLoss(x, y, target: targets, margin: 0.1),
      (1 - cosines[0] + max(0, cosines[1] - 0.1) + max(0, cosines[2] - 0.1)) / 3, "cosine")
    let triplet =
      (0..<3).map { max(0, distance(x, y, $0, 2) - min(distance(x, z, $0, 2), distance(y, z, $0, 2)) + 1) }
      .reduce(0, +) / 3
    close(tripletMarginLoss(anchor: x, positive: y, negative: z, swap: true), triplet, "triplet")
    close(
      tripletMarginWithDistanceLoss(
        anchor: x, positive: y, negative: z, distance: { pairwiseDistance($0, $1) }, swap: true),
      triplet, "triplet with distance")

    checkGradient(x, y) { marginRankingLoss($0, $1, target: signs, margin: 0.2) }
    checkGradient(x) { hingeEmbeddingLoss($0, target: signs) }
    checkGradient(x, y) { cosineSimilarity($0, $1) }
    checkGradient(x, y) { pairwiseDistance($0, $1, p: 3) }
    checkGradient(x, y) { cosineEmbeddingLoss($0, $1, target: targets) }
    checkGradient(x, y) { tripletMarginLoss(anchor: $0, positive: $1, negative: z, swap: true) }
    checkGradient(x, y) {
      tripletMarginWithDistanceLoss(
        anchor: $0, positive: $1, negative: z, distance: { pairwiseDistance($0, $1) })
    }
    checkGradient(x, y) {
      tripletMarginWithDistanceLoss(
        anchor: $0, positive: $1, negative: z, distance: { pairwiseDistance($0, $1) }, swap: true)
    }
    checkGradient(x, z) { tripletMarginLoss(anchor: y, positive: $0, negative: $1, swap: true) }
  }

  /// Every optional term switched on, since optimized builds are where gradients went wrong.
  @Test func gradientsWithEveryOptionOn() {
    let (x, y, positive, labels) = (x, y, positive, labels)
    let weight = D(shape: [4], values: [1, 2, 3, 4])
    let rows = random([3, 4], seed: 8, low: 0.1, high: 2)
    let targets = D(shape: [3, 4], values: signs.values.map { $0 > 0 ? 1 : 0 })
    let big = random([3, 4], seed: 9, low: 1.5, high: 6)
    checkGradient(positive) { bceLoss($0, targets, weight: rows) }
    checkGradient(x) { bceWithLogitsLoss($0, targets, weight: rows, positiveWeight: weight) }
    checkGradient(x) { poissonNLLLoss($0, big, full: true) }
    checkGradient(positive) { poissonNLLLoss($0, big, logInput: false, full: true) }
    checkGradient(x, positive) { gaussianNLLLoss($0, y, variance: $1, full: true) }
    checkGradient(x) { klDivLoss($0, x.softmax(), logTarget: false, reduction: .sum) }
    checkGradient(x) { multiMarginLoss($0, labels: labels, p: 2, margin: 0.7, weight: weight) }
    checkGradient(x) { multiLabelSoftMarginLoss($0, target: targets, weight: rows) }
    checkGradient(x) {
      crossEntropyLoss($0, labels: labels, weight: weight, labelSmoothing: 0.3, reduction: .sum)
    }
    checkGradient(x) { nllLoss($0, labels: labels, reduction: .none) }
    checkGradient(x, y) { pairwiseDistance($0, $1, p: 1, keepDimensions: true) }
    checkGradient(x, y) { cosineEmbeddingLoss($0, $1, target: D(shape: [3], values: [1, -1, 1]), margin: 0.3) }
  }

  /// Every path through the time steps that collapses to the target, added up.
  private func bruteForce(_ p: D, row: Int, steps: Int, target: [Int32]) -> Double {
    let classes = p.shape[2]
    var total = 0.0
    for code in 0..<Int(pow(Double(classes), Double(steps))) {
      var rest = code
      var path: [Int] = []
      for _ in 0..<steps {
        path.append(rest % classes)
        rest /= classes
      }
      let collapsed = path.enumerated().filter { $0.offset == 0 || path[$0.offset - 1] != $0.element }
        .map { $0.element }.filter { $0 != 0 }
      if collapsed == target.map({ Int($0) }) {
        total += exp(path.enumerated().map { p[row, $0.offset, $0.element] }.reduce(0, +))
      }
    }
    return -log(total)
  }

  @Test func connectionistTemporalClassification() {
    let logs = random([3, 5, 3], seed: 4).logSoftmax()
    let targets: [[Int32]] = [[1, 2], [2, 2], []]
    let lengths = [5, 4, 3]
    let each = ctcLoss(logs, targets: targets, inputLengths: lengths, reduction: .none)
    for row in 0..<3 {
      let want = bruteForce(logs, row: row, steps: lengths[row], target: targets[row])
      #expect(Swift.abs(each[row] - want) < 1e-9, "\(row): \(each[row]) \(want)")
    }
    close(
      ctcLoss(logs, targets: targets, inputLengths: lengths),
      (each[0] / 2 + each[1] / 2 + each[2]) / 3, "mean")
    for reduction in [Reduction.mean, .sum, .none] {
      checkGradient(logs) {
        ctcLoss($0, targets: targets, inputLengths: lengths, reduction: reduction)
      }
    }
    // Two equal labels need a blank between them, so two steps are not enough.
    let short = random([1, 2, 3]).logSoftmax()
    #expect(ctcLoss(short, targets: [[1, 1]]).item() == .infinity)
    #expect(ctcLoss(short, targets: [[1, 1]], zeroInfinity: true).item() == 0)
    let g = gradient(at: short) { ctcLoss($0, targets: [[1, 1]], zeroInfinity: true).item() }
    #expect(g.values.allSatisfy { $0 == 0 })
  }
}

@Suite struct SaturatedLossTests {
  /// PyTorch: the loss stops at 100 and the gradient is (x - y) / max(x (1 - x), 1e-12).
  @Test(arguments: [Device.cpu, .gpu])
  func binaryCrossEntropyStaysFiniteAtZeroAndOne(device: Device) {
    Compute.$device.withValue(device) {
      let x = Tensor<Float>(shape: [5], values: [0, 1, 0, 1, 0.5])
      let y = Tensor<Float>(shape: [5], values: [1, 0, 0, 1, 1])
      #expect(bceLoss(x, y, reduction: .none).values == [100, 100, 0, 0, 0.6931472])
      let g = gradient(at: x) { bceLoss($0, y, reduction: .sum).item() }
      #expect(g.values == [-1e12, 1e12, 0, 0, -2])
    }
  }
}
