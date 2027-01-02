import Foundation
import Nabla
import Testing

// Compares Nabla with PyTorch on the same inputs and weights. It runs only when
// NABLA_TORCH_FIXTURES names a file written by `scripts/torch_fixtures.py`.

private let fixturePath = ProcessInfo.processInfo.environment["NABLA_TORCH_FIXTURES"]

private struct Blob: Decodable {
  let shape: [Int]
  let data: [Double]
}

private struct Fixture: Decodable {
  let `in`: [String: Blob]
  let out: [String: Blob]

  subscript(_ key: String) -> Tensor<Float> {
    let blob = self.in[key]!
    return Tensor(shape: blob.shape, values: blob.data.map { Float($0) })
  }

  func ints(_ key: String) -> Tensor<Int32> {
    let blob = self.in[key]!
    return Tensor<Int32>(shape: blob.shape, values: blob.data.map { Int32($0) })
  }

  func has(_ key: String) -> Bool { self.in[key] != nil }
}

private typealias Results = [String: Tensor<Float>]
private typealias F32 = Tensor<Float>

private func unary(_ c: Fixture, _ f: @escaping @differentiable(reverse) (F32) -> F32) -> Results {
  let (y, back) = valueWithPullback(at: c["x"], of: f)
  return ["y": y, "gx": back(c["w"])]
}

private func one(_ c: Fixture, _ f: @escaping @differentiable(reverse) (F32) -> F32) -> Results {
  let (y, back) = valueWithPullback(at: c["input"], of: f)
  return ["y": y, "ginput": back(c["w"])]
}

private func two(
  _ c: Fixture, _ a: String, _ b: String, _ f: @escaping @differentiable(reverse) (F32, F32) -> F32
) -> Results {
  let (y, back) = valueWithPullback(at: c[a], c[b], of: f)
  let g = back(c["w"])
  return ["y": y, "g" + a: g.0, "g" + b: g.1]
}

private func triple(_ c: Fixture, _ f: @escaping @differentiable(reverse) (F32, F32, F32) -> F32) -> Results {
  let (y, back) = valueWithPullback(at: c["anchor"], c["positive"], c["negative"], of: f)
  let g = back(c["w"])
  return ["y": y, "ganchor": g.0, "gpositive": g.1, "gnegative": g.2]
}

// MARK: - Activations

private func activation(_ name: String, _ c: Fixture) -> Results? {
  switch name {
  case "relu": return unary(c) { $0.relu() }
  case "relu6": return unary(c) { $0.relu6() }
  case "tanh": return unary(c) { $0.tanh() }
  case "sigmoid": return unary(c) { $0.sigmoid() }
  case "silu": return unary(c) { $0.silu() }
  case "mish": return unary(c) { $0.mish() }
  case "softsign": return unary(c) { $0.softsign() }
  case "tanhshrink": return unary(c) { $0.tanhShrink() }
  case "elu": return unary(c) { $0.elu(alpha: 0.7) }
  case "selu": return unary(c) { $0.selu() }
  case "celu": return unary(c) { $0.celu(alpha: 0.6) }
  case "gelu": return unary(c) { $0.gelu() }
  case "gelu_tanh": return unary(c) { $0.gelu(approximate: true) }
  case "leaky_relu": return unary(c) { $0.leakyRelu(slope: 0.1) }
  case "softplus": return unary(c) { $0.softplus() }
  case "softplus_beta": return unary(c) { $0.softplus(beta: 2.5, threshold: 3) }
  case "logsigmoid": return unary(c) { $0.logSigmoid() }
  case "hardtanh": return unary(c) { $0.hardTanh(min: -0.5, max: 1.5) }
  case "hardsigmoid": return unary(c) { $0.hardSigmoid() }
  case "hardswish": return unary(c) { $0.hardSwish() }
  case "hardshrink": return unary(c) { $0.hardShrink(lambda: 0.4) }
  case "softshrink": return unary(c) { $0.softShrink(lambda: 0.4) }
  case "threshold": return unary(c) { $0.thresholded(0.1, value: -2) }
  case "glu": return unary(c) { $0.glu() }
  case "softmax": return unary(c) { $0.softmax() }
  case "softmin": return unary(c) { $0.softmin() }
  case "logsoftmax": return unary(c) { $0.logSoftmax() }
  case "erf": return unary(c) { $0.erf() }
  case "abs": return unary(c) { $0.abs() }
  case "prelu":
    var layer = PReLU(channels: 3)
    layer.slope = c["slope"]
    let (y, back) = valueWithPullback(at: layer, c["x"]) { $0($1) }
    let g = back(c["w"])
    return ["y": y, "gx": g.1, "gslope": g.0.slope]
  default: return nil
  }
}

// MARK: - Losses

private func loss(_ name: String, _ reduction: Reduction, _ c: Fixture) -> Results? {
  switch name {
  case "l1": return two(c, "input", "target") { l1Loss($0, $1, reduction: reduction) }
  case "mse": return two(c, "input", "target") { mseLoss($0, $1, reduction: reduction) }
  case "huber": return two(c, "input", "target") { huberLoss($0, $1, delta: 0.7, reduction: reduction) }
  case "smooth_l1":
    return two(c, "input", "target") { smoothL1Loss($0, $1, beta: 0.7, reduction: reduction) }
  case "nll":
    let labels = c.ints("labels"), weight = c["weight"]
    return one(c) { nllLoss($0, labels: labels, weight: weight, reduction: reduction) }
  case "cross_entropy":
    let labels = c.ints("labels")
    return one(c) { crossEntropyLoss($0, labels: labels, reduction: reduction) }
  case "cross_entropy_all":
    let labels = c.ints("labels"), weight = c["weight"]
    return one(c) {
      crossEntropyLoss(
        $0, labels: labels, weight: weight, labelSmoothing: 0.15, reduction: reduction)
    }
  case "linear_cross_entropy":
    let labels = c.ints("labels")
    return two(c, "input", "weight") {
      linearCrossEntropyLoss($0, weight: $1, labels: labels, reduction: reduction)
    }
  case "bce":
    let target = c["target"], weight = c["weight"]
    return one(c) { bceLoss($0, target, weight: weight, reduction: reduction) }
  case "bce_logits":
    let target = c["target"], weight = c["weight"], positive = c["positive"]
    return one(c) {
      bceWithLogitsLoss(
        $0, target, weight: weight, positiveWeight: positive, reduction: reduction)
    }
  case "poisson":
    let target = c["target"]
    return one(c) { poissonNLLLoss($0, target, full: true, reduction: reduction) }
  case "poisson_linear":
    let target = c["target"]
    return one(c) { poissonNLLLoss($0, target, logInput: false, reduction: reduction) }
  case "gaussian":
    let target = c["target"]
    return two(c, "input", "variance") {
      gaussianNLLLoss($0, target, variance: $1, full: true, reduction: reduction)
    }
  case "kl":
    let target = c["target"]
    return one(c) { klDivLoss($0, target, reduction: reduction) }
  case "kl_log":
    let target = c["target"]
    return one(c) { klDivLoss($0, target, logTarget: true, reduction: reduction) }
  case "kl_batchmean":
    let target = c["target"]
    return one(c) { klDivLoss($0, target, batchMean: true) }
  case "margin_ranking":
    let target = c["target"]
    return two(c, "first", "second") {
      marginRankingLoss($0, $1, target: target, margin: 0.3, reduction: reduction)
    }
  case "hinge":
    let target = c["target"]
    return one(c) { hingeEmbeddingLoss($0, target: target, margin: 0.8, reduction: reduction) }
  case "soft_margin":
    let target = c["target"]
    return one(c) { softMarginLoss($0, target: target, reduction: reduction) }
  case "multilabel_soft":
    let target = c["target"], weight = c["weight"]
    return one(c) {
      multiLabelSoftMarginLoss($0, target: target, weight: weight, reduction: reduction)
    }
  case "multilabel_margin":
    let labels = c.ints("labels")
    return one(c) { multiLabelMarginLoss($0, labels: labels, reduction: reduction) }
  case "multi_margin":
    let labels = c.ints("labels")
    return one(c) { multiMarginLoss($0, labels: labels, reduction: reduction) }
  case "multi_margin_all":
    let labels = c.ints("labels"), weight = c["weight"]
    return one(c) {
      multiMarginLoss($0, labels: labels, p: 2, margin: 0.6, weight: weight, reduction: reduction)
    }
  case "cosine_embedding":
    let target = c["target"]
    return two(c, "first", "second") {
      cosineEmbeddingLoss($0, $1, target: target, margin: 0.2, reduction: reduction)
    }
  case "triplet":
    return triple(c) {
      tripletMarginLoss(anchor: $0, positive: $1, negative: $2, reduction: reduction)
    }
  case "triplet_swap":
    return triple(c) {
      tripletMarginLoss(
        anchor: $0, positive: $1, negative: $2, margin: 2, p: 3, swap: true, reduction: reduction)
    }
  case "triplet_distance":
    return triple(c) {
      tripletMarginWithDistanceLoss(
        anchor: $0, positive: $1, negative: $2,
        distance: { a, b in Tensor<Float>(1) - cosineSimilarity(a, b) }, swap: true,
        reduction: reduction)
    }
  case "cosine_similarity": return two(c, "first", "second") { cosineSimilarity($0, $1) }
  case "pairwise": return two(c, "first", "second") { pairwiseDistance($0, $1, p: 3) }
  case "ctc":
    return one(c) {
      ctcLoss(
        $0.logSoftmax(), targets: [[1, 2, 2], [3], [1, 4, 1, 2]], inputLengths: [9, 7, 8],
        reduction: reduction)
    }
  default: return nil
  }
}

// MARK: - Layers

private func layerResults<L: Layer>(
  _ layer: L, _ c: Fixture, mode: Mode = .inference,
  _ gradients: (L.TangentVector) -> Results
) -> Results where L.Input == F32, L.Output == F32, L.TangentVector: ParameterVector {
  let (y, back) = valueWithPullback(at: layer, c["x"]) { $0($1, mode: mode) }
  let g = back(c["w"])
  var results = gradients(g.0)
  results["y"] = y
  results["gx"] = g.1
  return results
}

private func convolution(_ name: String, _ c: Fixture) -> Results? {
  var generator = SeededGenerator(seed: 0)
  switch name {
  case "conv1d", "conv1d_dilated":
    var layer =
      name == "conv1d"
      ? Conv1D(inputs: 4, outputs: 6, size: 3, stride: 2, padding: 1, using: &generator)
      : Conv1D(inputs: 4, outputs: 6, size: 3, dilation: 2, groups: 2, using: &generator)
    (layer.weight, layer.bias) = (c["weight"], c["bias"])
    return layerResults(layer, c) { ["gweight": $0.weight, "gbias": $0.bias] }
  case "conv2d", "conv2d_all":
    var layer =
      name == "conv2d"
      ? Conv2D(inputs: 4, outputs: 6, size: 3, using: &generator)
      : Conv2D(
        inputs: 4, outputs: 6, size: 3, stride: 2, padding: 1, dilation: 2, groups: 2,
        using: &generator)
    (layer.weight, layer.bias) = (c["weight"], c["bias"])
    return layerResults(layer, c) { ["gweight": $0.weight, "gbias": $0.bias] }
  case "conv3d":
    var layer = Conv3D(inputs: 4, outputs: 6, size: 2, stride: 2, padding: 1, using: &generator)
    (layer.weight, layer.bias) = (c["weight"], c["bias"])
    return layerResults(layer, c) { ["gweight": $0.weight, "gbias": $0.bias] }
  case "convt1d", "convt2d", "convt3d":
    var layer: ConvTranspose
    if name == "convt1d" {
      layer = ConvTranspose(
        inputs: 4, outputs: 6, size: [3], stride: 2, padding: 1, outputPadding: 1, using: &generator)
    } else if name == "convt2d" {
      layer = ConvTranspose(
        inputs: 4, outputs: 6, size: [3, 3], stride: 2, padding: 1, dilation: 2, groups: 2,
        using: &generator)
    } else {
      layer = ConvTranspose(inputs: 4, outputs: 6, size: [2, 2, 2], stride: 2, using: &generator)
    }
    (layer.weight, layer.bias) = (c["weight"], c["bias"])
    return layerResults(layer, c) { ["gweight": $0.weight, "gbias": $0.bias] }
  default: return nil
  }
}

private func pooling(_ name: String, _ c: Fixture, _ all: [String: Fixture]) -> Results? {
  let dims = Int(String(name.last!))!
  var kind = String(name.dropLast())
  if kind.hasSuffix("_") { kind.removeLast() }
  let target = Array([4, 3, 2][..<dims])
  switch kind {
  case "max": return unary(c) { $0.maxPool(size: [3], stride: [2], padding: [1]) }
  case "max_dilated": return unary(c) { $0.maxPool(size: [2], stride: [1], dilation: [2]) }
  case "avg": return unary(c) { $0.avgPool(size: [3], stride: [2], padding: [1]) }
  case "avg_nopad":
    return unary(c) { $0.avgPool(size: [3], stride: [2], padding: [1], countPadding: false) }
  case "adaptive_max": return unary(c) { $0.adaptiveMaxPool(output: target) }
  case "adaptive_avg": return unary(c) { $0.adaptiveAvgPool(output: target) }
  case "lp2": return unary(c) { $0.lpPool(p: 2, size: [2]) }
  case "lp3": return unary(c) { $0.lpPool(p: 3, size: [3], stride: [2]) }
  case "indices":
    return ["y": cast(c["x"].maxPoolIndices(size: [2]))]
  case "unpool":
    let source = all["pool.indices\(dims)"]!
    let indices = source["x"].maxPoolIndices(size: [2])
    let size = Array(source["x"].shape.dropFirst().dropLast())
    return unary(c) { $0.maxUnpool(indices, output: size) }
  default: return nil
  }
}

private func cast(_ x: Tensor<Int32>) -> F32 {
  Tensor(shape: x.shape, values: x.values.map { Float($0) })
}

private func reshaping(_ name: String, _ c: Fixture) -> Results? {
  let pads: [[(Int, Int)]] = [[(2, 1)], [(1, 3), (2, 1)], [(1, 1), (2, 0), (1, 2)]]
  let sizes = [[9], [7, 6], [5, 4, 3]]
  switch name {
  case "fold":
    return unary(c) { $0.combiningWindows(output: [5, 5], size: [2], stride: [2], padding: [1]) }
  case "unfold":
    return unary(c) { $0.windows(size: [2, 3], stride: [2], padding: [1], dilation: [2]) }
  case "shuffle.pixel": return unary(c) { $0.pixelShuffled(2) }
  case "shuffle.unpixel": return unary(c) { $0.pixelUnshuffled(2) }
  case "shuffle.channel": return unary(c) { $0.channelShuffled(groups: 3) }
  default: break
  }
  let dims = Int(String(name.last!))!
  let kind = String(name.dropLast())
  let mode: PaddingMode?
  switch kind {
  case "pad.zero": mode = .constant(0)
  case "pad.constant": mode = .constant(0.5)
  case "pad.reflect": mode = .reflect
  case "pad.replicate": mode = .replicate
  case "pad.circular": mode = .circular
  default: mode = nil
  }
  if let mode {
    let amounts = pads[dims - 1]
    return unary(c) { $0.padded(amounts, mode: mode) }
  }
  let size = sizes[dims - 1]
  let small = Array([2, 2, 2][..<dims])
  switch kind {
  case "up.nearest": return unary(c) { $0.upsampled(to: size) }
  case "up.linear": return unary(c) { $0.upsampled(to: size, mode: .linear()) }
  case "up.aligned": return unary(c) { $0.upsampled(to: size, mode: .linear(alignCorners: true)) }
  case "up.shrink": return unary(c) { $0.upsampled(to: small, mode: .linear()) }
  default: return nil
  }
}

private func normalization(_ name: String, _ c: Fixture) -> Results? {
  if name.hasPrefix("batch") {
    var layer = BatchNorm(channels: 3)
    (layer.scale, layer.offset) = (c["scale"], c["offset"])
    if name.hasPrefix("batch_record") {
      _ = layer(c["x"], mode: .training)
      return ["mean": layer.statistics.mean, "variance": layer.statistics.variance]
    }
    if c.has("mean") {
      layer.statistics.mean = c["mean"]
      layer.statistics.variance = c["variance"]
    }
    return layerResults(layer, c, mode: name.hasPrefix("batch_train") ? .training : .inference) {
      ["gscale": $0.scale, "goffset": $0.offset]
    }
  }
  if name.hasPrefix("instance") { return unary(c) { InstanceNorm()($0) } }
  if name.hasPrefix("local") {
    let size = Int(String(name.last!))!
    return unary(c) { $0.localResponseNormalized(size: size, alpha: 0.5, beta: 0.6, k: 1.5) }
  }
  switch name {
  case "group":
    var layer = GroupNorm(groups: 2, channels: 6)
    (layer.scale, layer.offset) = (c["scale"], c["offset"])
    return layerResults(layer, c) { ["gscale": $0.scale, "goffset": $0.offset] }
  case "layer":
    var layer = LayerNorm(dimensions: 6)
    (layer.scale, layer.offset) = (c["scale"], c["offset"])
    return layerResults(layer, c) { ["gscale": $0.scale, "goffset": $0.offset] }
  case "rms":
    var layer = RMSNorm(dimensions: 6)
    layer.scale = c["scale"]
    return layerResults(layer, c) { ["gscale": $0.scale] }
  default: return nil
  }
}

// MARK: - Recurrent

private func setWeights(_ cell: inout RNNCell, _ c: Fixture, _ i: String) {
  (cell.inputWeight, cell.hiddenWeight, cell.bias) = (c["input" + i], c["hidden" + i], c["bias" + i])
  cell.hiddenBias = c["hbias" + i]
}
private func setWeights(_ cell: inout LSTMCell, _ c: Fixture, _ i: String) {
  (cell.inputWeight, cell.hiddenWeight, cell.bias) = (c["input" + i], c["hidden" + i], c["bias" + i])
  cell.hiddenBias = c["hbias" + i]
}
private func setWeights(_ cell: inout GRUCell, _ c: Fixture, _ i: String) {
  (cell.inputWeight, cell.hiddenWeight, cell.bias) = (c["input" + i], c["hidden" + i], c["bias" + i])
  cell.hiddenBias = c["hbias" + i]
}

private func cellResults(_ kind: String, _ c: Fixture) -> Results? {
  var generator = SeededGenerator(seed: 0)
  switch kind {
  case "rnn", "relu":
    var cell = RNNCell(inputs: 3, hidden: 4, relu: kind == "relu", using: &generator)
    setWeights(&cell, c, "")
    let (y, back) = valueWithPullback(at: cell, c["x"], c["state"]) { $0($1, $2) }
    let g = back(c["w"])
    return [
      "y": y, "gx": g.1, "gstate": g.2, "ginput": g.0.inputWeight, "ghidden": g.0.hiddenWeight,
      "gbias": g.0.bias, "ghbias": g.0.hiddenBias,
    ]
  case "lstm":
    var cell = LSTMCell(inputs: 3, hidden: 4, using: &generator)
    setWeights(&cell, c, "")
    let (y, back) = valueWithPullback(at: cell, c["x"], c["state"]) { $0($1, $2) }
    let g = back(c["w"])
    return [
      "y": y, "gx": g.1, "gstate": g.2, "ginput": g.0.inputWeight, "ghidden": g.0.hiddenWeight,
      "gbias": g.0.bias, "ghbias": g.0.hiddenBias,
    ]
  case "gru":
    var cell = GRUCell(inputs: 3, hidden: 4, using: &generator)
    setWeights(&cell, c, "")
    let (y, back) = valueWithPullback(at: cell, c["x"], c["state"]) { $0($1, $2) }
    let g = back(c["w"])
    return [
      "y": y, "gx": g.1, "gstate": g.2, "ginput": g.0.inputWeight, "ghidden": g.0.hiddenWeight,
      "gbias": g.0.bias, "ghbias": g.0.hiddenBias,
    ]
  default: return nil
  }
}

private func recurrent<Cell: RecurrentCell>(
  _ layer: Recurrent<Cell>, _ c: Fixture,
  _ gradients: (Cell.TangentVector, String) -> Results
) -> Results where Cell.TangentVector: ParameterVector {
  let x = c["x"], state = c["state"], w = c["w"], wf = c["wf"]
  let result = layer.run(x, from: state)
  let g = gradient(at: layer, x, state) { layer, x, state -> Float in
    let r = layer.run(x, from: state)
    return (r.output * w).sum().item() + (r.state * wf).sum().item()
  }
  var results: Results = ["y": result.output, "final": result.state, "gx": g.1, "gstate": g.2]
  for (index, cell) in g.0.cells.base.enumerated() {
    results.merge(gradients(cell, String(index))) { a, _ in a }
  }
  return results
}

private func recurrentResults(_ name: String, _ c: Fixture) -> Results? {
  let parts = name.split(separator: ".").map(String.init)
  let layers = Int(parts[1])!, both = parts[2] == "2"
  var generator = SeededGenerator(seed: 0)
  switch parts[0] {
  case "rnn":
    var layer = RNN(inputs: 3, hidden: 4, layers: layers, bidirectional: both, using: &generator)
    for i in layer.cells.indices { setWeights(&layer.cells[i], c, String(i)) }
    return recurrent(layer, c) { g, i in
      [
        "ginput" + i: g.inputWeight, "ghidden" + i: g.hiddenWeight, "gbias" + i: g.bias,
        "ghbias" + i: g.hiddenBias,
      ]
    }
  case "lstm":
    var layer = LSTM(inputs: 3, hidden: 4, layers: layers, bidirectional: both, using: &generator)
    for i in layer.cells.indices { setWeights(&layer.cells[i], c, String(i)) }
    return recurrent(layer, c) { g, i in
      [
        "ginput" + i: g.inputWeight, "ghidden" + i: g.hiddenWeight, "gbias" + i: g.bias,
        "ghbias" + i: g.hiddenBias,
      ]
    }
  case "gru":
    var layer = GRU(inputs: 3, hidden: 4, layers: layers, bidirectional: both, using: &generator)
    for i in layer.cells.indices { setWeights(&layer.cells[i], c, String(i)) }
    return recurrent(layer, c) { g, i in
      [
        "ginput" + i: g.inputWeight, "ghidden" + i: g.hiddenWeight, "gbias" + i: g.bias,
        "ghbias" + i: g.hiddenBias,
      ]
    }
  default: return nil
  }
}

// MARK: - Attention and transformers

private func set(_ dense: inout Dense, _ c: Fixture, _ p: String) {
  (dense.weight, dense.bias) = (c[p + "weight"], c[p + "bias"])
}
private func set(_ norm: inout LayerNorm, _ c: Fixture, _ p: String) {
  (norm.scale, norm.offset) = (c[p + "scale"], c[p + "offset"])
}
private func set(_ a: inout MultiheadAttention, _ c: Fixture, _ p: String) {
  set(&a.query, c, p + "query.")
  set(&a.key, c, p + "key.")
  set(&a.value, c, p + "value.")
  set(&a.output, c, p + "output.")
}
private func set(_ f: inout FeedForward, _ c: Fixture, _ p: String) {
  set(&f.expand, c, p + "expand.")
  set(&f.contract, c, p + "contract.")
}
private func set(_ l: inout TransformerEncoderLayer, _ c: Fixture, _ p: String) {
  set(&l.attention, c, p + "attention.")
  set(&l.feedForward, c, p)
  set(&l.attentionNorm, c, p + "norm1.")
  set(&l.feedForwardNorm, c, p + "norm2.")
}
private func set(_ l: inout TransformerDecoderLayer, _ c: Fixture, _ p: String) {
  set(&l.attention, c, p + "attention.")
  set(&l.memoryAttention, c, p + "memory.")
  set(&l.feedForward, c, p)
  set(&l.attentionNorm, c, p + "norm1.")
  set(&l.memoryNorm, c, p + "norm2.")
  set(&l.feedForwardNorm, c, p + "norm3.")
}

private func grads(_ g: Dense.TangentVector, _ p: String) -> Results {
  ["g" + p + "weight": g.weight, "g" + p + "bias": g.bias]
}
private func grads(_ g: LayerNorm.TangentVector, _ p: String) -> Results {
  ["g" + p + "scale": g.scale, "g" + p + "offset": g.offset]
}
private func merged(_ list: [Results]) -> Results {
  list.reduce(into: [:]) { $0.merge($1) { a, _ in a } }
}
private func grads(_ g: MultiheadAttention.TangentVector, _ p: String) -> Results {
  merged([
    grads(g.query, p + "query."), grads(g.key, p + "key."), grads(g.value, p + "value."),
    grads(g.output, p + "output."),
  ])
}
private func grads(_ g: FeedForward.TangentVector, _ p: String) -> Results {
  merged([grads(g.expand, p + "expand."), grads(g.contract, p + "contract.")])
}
private func grads(_ g: TransformerEncoderLayer.TangentVector, _ p: String) -> Results {
  merged([
    grads(g.attention, p + "attention."), grads(g.feedForward, p),
    grads(g.attentionNorm, p + "norm1."), grads(g.feedForwardNorm, p + "norm2."),
  ])
}
private func grads(_ g: TransformerDecoderLayer.TangentVector, _ p: String) -> Results {
  merged([
    grads(g.attention, p + "attention."), grads(g.memoryAttention, p + "memory."),
    grads(g.feedForward, p), grads(g.attentionNorm, p + "norm1."),
    grads(g.memoryNorm, p + "norm2."), grads(g.feedForwardNorm, p + "norm3."),
  ])
}

private func attention(_ name: String, _ c: Fixture) -> Results {
  var generator = SeededGenerator(seed: 0)
  var layer = MultiheadAttention(
    dimensions: 8, heads: 2, keyDimensions: name == "same" ? nil : 3,
    valueDimensions: name == "same" ? nil : 5, using: &generator)
  set(&layer, c, "")
  let mask = c["mask"], padding = c["padding"]
  let q = c["q"], k = c["k"], v = c["v"]
  let (y, back) = valueWithPullback(at: layer, q, k) { $0($1, $2, v, mask: mask, padding: padding) }
  let g = back(c["w"])
  let valuesBack = pullback(at: v) { layer(q, k, $0, mask: mask, padding: padding) }
  var results = grads(g.0, "")
  results["y"] = y
  results["gq"] = g.1
  results["gk"] = g.2
  results["gv"] = valuesBack(c["w"])
  // PyTorch reports the weights averaged over the heads.
  results["weights"] = layer.weights(c["q"], c["k"], mask: mask, padding: padding).mean(axes: [1])
  return results
}

private func transformer(_ name: String, _ c: Fixture) -> Results? {
  var generator = SeededGenerator(seed: 0)
  let first = name.hasSuffix("pre")
  let activation: Activation = first ? .gelu() : .relu
  switch name {
  case "encoder.post", "encoder.pre":
    var layer = TransformerEncoderLayer(
      dimensions: 8, heads: 2, feedForward: 12, activation: activation, normalizeFirst: first,
      using: &generator)
    set(&layer, c, "")
    let mask = c["mask"]
    let (y, back) = valueWithPullback(at: layer, c["x"]) { $0($1, mask: mask) }
    let g = back(c["w"])
    var results = grads(g.0, "")
    results["y"] = y
    results["gx"] = g.1
    return results
  case "decoder.post", "decoder.pre":
    var layer = TransformerDecoderLayer(
      dimensions: 8, heads: 2, feedForward: 12, activation: activation, normalizeFirst: first,
      using: &generator)
    set(&layer, c, "")
    let mask = c["mask"]
    let (y, back) = valueWithPullback(at: layer, c["x"], c["memory"]) {
      $0($1, memory: $2, mask: mask)
    }
    let g = back(c["w"])
    var results = grads(g.0, "")
    results["y"] = y
    results["gx"] = g.1
    results["gmemory"] = g.2
    return results
  case "whole":
    var model = Transformer(
      dimensions: 8, heads: 2, encoderLayers: 2, decoderLayers: 2, feedForward: 12, dropout: 0,
      using: &generator)
    for i in 0..<2 {
      set(&model.encoder.layers[i], c, "encoder\(i).")
      set(&model.decoder.layers[i], c, "decoder\(i).")
    }
    set(&model.encoder.norm, c, "encoder.")
    set(&model.decoder.norm, c, "decoder.")
    let mask = c["mask"]
    let (y, back) = valueWithPullback(at: model, c["source"], c["target"]) {
      $0($1, $2, targetMask: mask)
    }
    let g = back(c["w"])
    var results = merged([
      grads(g.0.encoder.norm, "encoder."), grads(g.0.decoder.norm, "decoder."),
      grads(g.0.encoder.layers.base[0], "encoder0."),
      grads(g.0.encoder.layers.base[1], "encoder1."),
      grads(g.0.decoder.layers.base[0], "decoder0."),
      grads(g.0.decoder.layers.base[1], "decoder1."),
    ])
    results["y"] = y
    results["gsource"] = g.1
    results["gtarget"] = g.2
    return results
  default: return nil
  }
}

// MARK: - Everything else

private func other(_ name: String, _ c: Fixture) throws -> Results? {
  var generator = SeededGenerator(seed: 0)
  switch name {
  case "linear":
    var layer = Dense(inputs: 4, outputs: 3, using: &generator)
    set(&layer, c, "")
    return layerResults(layer, c) { ["gweight": $0.weight, "gbias": $0.bias] }
  case "bilinear":
    var layer = Bilinear(first: 3, second: 4, outputs: 2, using: &generator)
    (layer.weight, layer.bias) = (c["weight"], c["bias"])
    let second = c["second"]
    let (y, back) = valueWithPullback(at: layer, c["x"]) { $0($1, second) }
    let g = back(c["w"])
    return ["y": y, "gx": g.1, "gweight": g.0.weight, "gbias": g.0.bias]
  case "embedding_bag.sum", "embedding_bag.mean", "embedding_bag.max":
    let pooling: EmbeddingBag.Pooling =
      name.hasSuffix("sum") ? .sum : name.hasSuffix("mean") ? .mean : .max
    var bag = EmbeddingBag(vocabulary: 6, dimensions: 3, pooling: pooling, using: &generator)
    bag.table = c["table"]
    let ids = c.ints("ids")
    let (y, back) = valueWithPullback(at: bag) { $0(ids) }
    return ["y": y, "gtable": back(c["w"]).table]
  case "adaptive_softmax":
    var layer = AdaptiveLogSoftmax(inputs: 16, classes: 20, cutoffs: [4, 10], using: &generator)
    layer.head = c["head.weight"]
    for i in 0..<2 {
      layer.projections[i] = c["projection\(i).weight"]
      layer.outputs[i] = c["output\(i).weight"]
    }
    let targets = c.ints("target").values
    let (value, back) = valueWithPullback(at: layer, c["x"]) { $0.loss($1, targets: targets) }
    let g = back(Tensor(1))
    var results: Results = [
      "loss": value, "log": layer.logProbabilities(c["x"]), "predict": cast(layer.predict(c["x"])),
      "gx": g.1, "ghead.weight": g.0.head,
    ]
    for i in 0..<2 {
      results["gprojection\(i).weight"] = g.0.projections.base[i]
      results["goutput\(i).weight"] = g.0.outputs.base[i]
    }
    return results
  case "util.clip_norm.1", "util.clip_norm.2", "util.clip_norm.inf":
    var g = [c["a"], c["b"]]
    var view = [F32].DifferentiableView(g)
    let p: Float = name.hasSuffix("1") ? 1 : name.hasSuffix("2") ? 2 : .infinity
    let norm = view.clipNorm(to: 1.5, p: p)
    g = view.base
    return ["norm": Tensor(norm), "a": g[0], "b": g[1]]
  case "util.clip_value":
    var view = [F32].DifferentiableView([c["a"], c["b"]])
    view.clipValues(to: 2)
    return ["a": view.base[0], "b": view.base[1]]
  case "util.weight_norm": return ["y": c["v"].weightNormalized(magnitude: c["magnitude"])]
  case "util.spectral_norm": return ["y": c["x"].spectralNormalized(iterations: 200)]
  case "util.prune_l1": return ["y": Pruning.smallest(c["x"], amount: 0.3)]
  case "util.prune_structured2": return ["y": Pruning.structured(c["x"], amount: 0.4, n: 2, axis: 0)]
  case "util.prune_structured1": return ["y": Pruning.structured(c["x"], amount: 0.5, n: 1, axis: 1)]
  case "util.prune_global":
    let masks = Pruning.global([c["x"], c["other"]], amount: 0.35)
    return ["y": masks[0], "z": masks[1]]
  case "util.fuse":
    var layer = Dense(inputs: 4, outputs: 3, using: &generator)
    set(&layer, c, "")
    var norm = BatchNorm(channels: 3)
    (norm.scale, norm.offset) = (c["scale"], c["offset"])
    norm.statistics.mean = c["mean"]
    norm.statistics.variance = c["variance"]
    let fused = layer.fused(with: norm)
    return ["weight": fused.weight, "bias": fused.bias]
  case "util.pad_sequence": return ["y": padSequences([c["a"], c["b"], c["c"]], value: 7)]
  default: return nil
  }
}

private func results(_ name: String, _ c: Fixture, _ all: [String: Fixture]) throws -> Results? {
  let parts = name.split(separator: ".", maxSplits: 1).map(String.init)
  let rest = parts.count > 1 ? parts[1] : ""
  switch parts[0] {
  case "act": return activation(rest, c)
  case "loss":
    let pieces = rest.split(separator: ".").map(String.init)
    let reduction: Reduction = pieces[1] == "mean" ? .mean : pieces[1] == "sum" ? .sum : .none
    return loss(pieces[0], reduction, c)
  case "pool": return pooling(rest, c, all)
  case "fold", "unfold": return reshaping(name, c)
  case "pad", "up", "shuffle": return reshaping(name, c)
  case "norm": return normalization(rest, c)
  case "cell": return cellResults(rest, c)
  case "recurrent": return recurrentResults(rest, c)
  case "attention": return attention(rest, c)
  case "transformer": return transformer(rest, c)
  default:
    if let found = convolution(name, c) { return found }
    return try other(name, c)
  }
}

@Suite struct TorchComparisonTests {
  @Test(.enabled(if: fixturePath != nil))
  func matchesPyTorch() throws {
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true  // for Infinity
    let all = try decoder.decode(
      [String: Fixture].self, from: Data(contentsOf: URL(fileURLWithPath: fixturePath!)))
    let tolerance = Double(ProcessInfo.processInfo.environment["NABLA_TORCH_TOLERANCE"] ?? "") ?? 1e-4
    var compared = 0
    var failures: [String] = []
    for name in all.keys.sorted() {
      let fixture = all[name]!
      guard let got = try results(name, fixture, all) else {
        failures.append("\(name): no Nabla counterpart in this test")
        continue
      }
      for (key, want) in fixture.out.sorted(by: { $0.key < $1.key }) {
        compared += 1
        guard let value = got[key] else {
          failures.append("\(name) \(key): not produced")
          continue
        }
        if value.shape != want.shape {
          failures.append("\(name) \(key): shape \(value.shape), PyTorch \(want.shape)")
          continue
        }
        var worst = 0.0, at = -1
        for (i, (a, b)) in zip(value.values, want.data).enumerated() {
          let (a, b) = (Double(a), Double(Float(b)))
          if a == b || (a.isNaN && b.isNaN) { continue }
          let error = abs(a - b) / max(1, abs(b))
          if !(error <= worst) { (worst, at) = (error.isNaN ? .infinity : error, i) }
        }
        if worst > tolerance {
          failures.append(
            "\(name) \(key): element \(at) is \(value.values[at]), PyTorch \(want.data[at])")
        }
      }
    }
    print("TORCH compared \(compared) tensors in \(all.count) cases, \(failures.count) differ")
    for failure in failures { print("TORCH \(failure)") }
    #expect(failures.isEmpty)
  }
}
