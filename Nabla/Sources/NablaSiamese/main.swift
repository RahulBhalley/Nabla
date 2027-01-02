// github.com/pytorch/examples/siamese_network: are two digits the same? A ResNet-18 without
// pretrained weights describes each image, and two dense layers compare the descriptions.
//
//   scripts/swiftw run NablaSiamese -c release      # NABLA_EPOCHS, default 14
//
// NABLA_STEPS stops each training epoch after that many batches, for a quick try.
import ExampleSupport
import Foundation
import Nabla

useGPUByDefault()

// torchvision's convolutions have no bias. Nabla's always have one, but every convolution
// here feeds a batch normalization, which removes it, so its gradient stays at about zero.

/// A convolution with torchvision's ResNet weights: normal, scaled by the fan out.
func resnetConvolution(
  _ inputs: Int, _ outputs: Int, size: Int, stride: Int = 1, padding: Int = 0,
  using g: inout SeededGenerator
) -> Conv2D {
  var layer = Conv2D(
    inputs: inputs, outputs: outputs, size: size, stride: stride, padding: padding, using: &g)
  layer.weight = .randomNormal(
    layer.weight.shape, standardDeviation: (2 / Double(outputs * size * size)).squareRoot(),
    using: &g)
  return layer
}

/// Two 3x3 convolutions added to their input.
@Model
struct BasicBlock: Layer {
  var conv1: Conv2D
  var conv2: Conv2D
  var norm1: BatchNorm
  var norm2: BatchNorm

  init(channels: Int, using g: inout SeededGenerator) {
    conv1 = resnetConvolution(channels, channels, size: 3, padding: 1, using: &g)
    conv2 = resnetConvolution(channels, channels, size: 3, padding: 1, using: &g)
    norm1 = BatchNorm(channels: channels)
    norm2 = BatchNorm(channels: channels)
  }

  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let hidden = norm1(conv1(input), mode: mode).relu()
    return (norm2(conv2(hidden), mode: mode) + input).relu()
  }
}

/// A basic block that halves the image and widens it. The input reaches the sum through a
/// 1x1 convolution.
@Model
struct DownBlock: Layer {
  var conv1: Conv2D
  var conv2: Conv2D
  var shortcut: Conv2D
  var norm1: BatchNorm
  var norm2: BatchNorm
  var shortcutNorm: BatchNorm

  init(inputs: Int, outputs: Int, using g: inout SeededGenerator) {
    conv1 = resnetConvolution(inputs, outputs, size: 3, stride: 2, padding: 1, using: &g)
    conv2 = resnetConvolution(outputs, outputs, size: 3, padding: 1, using: &g)
    shortcut = resnetConvolution(inputs, outputs, size: 1, stride: 2, using: &g)
    norm1 = BatchNorm(channels: outputs)
    norm2 = BatchNorm(channels: outputs)
    shortcutNorm = BatchNorm(channels: outputs)
  }

  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let hidden = norm1(conv1(input), mode: mode).relu()
    let skipped = shortcutNorm(shortcut(input), mode: mode)
    return (norm2(conv2(hidden), mode: mode) + skipped).relu()
  }
}

/// ResNet-18 up to its average pooling, for one channel images.
@Model
struct ResNet18: Layer {
  var conv1: Conv2D
  var norm1: BatchNorm
  var block1: BasicBlock
  var block2: BasicBlock
  var block3: DownBlock
  var block4: BasicBlock
  var block5: DownBlock
  var block6: BasicBlock
  var block7: DownBlock
  var block8: BasicBlock

  init(using g: inout SeededGenerator) {
    conv1 = Conv2D(inputs: 1, outputs: 64, size: 7, stride: 2, padding: 3, using: &g)
    // The example replaces this layer, so it has PyTorch's default weights.
    conv1.weight = .randomUniform(conv1.weight.shape, low: -1.0 / 7, high: 1.0 / 7, using: &g)
    norm1 = BatchNorm(channels: 64)
    block1 = BasicBlock(channels: 64, using: &g)
    block2 = BasicBlock(channels: 64, using: &g)
    block3 = DownBlock(inputs: 64, outputs: 128, using: &g)
    block4 = BasicBlock(channels: 128, using: &g)
    block5 = DownBlock(inputs: 128, outputs: 256, using: &g)
    block6 = BasicBlock(channels: 256, using: &g)
    block7 = DownBlock(inputs: 256, outputs: 512, using: &g)
    block8 = BasicBlock(channels: 512, using: &g)
  }

  /// `[batch, height, width, 1]` images to `[batch, 512]` features.
  @differentiable(reverse)
  func callAsFunction(_ images: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    var x = norm1(conv1(images), mode: mode).relu()
    x = x.maxPool(size: [3], stride: [2], padding: [1])
    x = block2(block1(x, mode: mode), mode: mode)
    x = block4(block3(x, mode: mode), mode: mode)
    x = block6(block5(x, mode: mode), mode: mode)
    x = block8(block7(x, mode: mode), mode: mode)
    return x.mean(axes: [1, 2])
  }
}

@Model
struct SiameseNetwork {
  var resnet: ResNet18
  var fc1: Dense
  var fc2: Dense

  init(using g: inout SeededGenerator) {
    resnet = ResNet18(using: &g)
    fc1 = Dense(inputs: 1024, outputs: 256, activation: .relu, using: &g)
    fc2 = Dense(inputs: 256, outputs: 1, activation: .sigmoid, using: &g)
    fc1.bias = .full([256], 0.01)
    fc2.bias = .full([1], 0.01)
  }

  /// `[batch, 1]` probabilities that each pair shows the same digit.
  @differentiable(reverse)
  func callAsFunction(_ first: Tensor<Float>, _ second: Tensor<Float>, mode: Mode) -> Tensor<Float> {
    let a = resnet(first, mode: mode)
    let b = resnet(second, mode: mode)
    return fc2(fc1(a.concatenated(with: b, axis: 1), mode: mode), mode: mode)
  }
}

/// MNIST with its examples grouped by digit, giving pairs of images.
struct Pairs {
  let images: Tensor<Float>
  let groups: [[Int32]]
  let count: Int

  init(_ set: LabeledDataset) {
    images = set.inputs
    count = set.count
    var groups = [[Int32]](repeating: [], count: 10)
    for (index, label) in set.labels.values.enumerated() {
      groups[Int(label)].append(Int32(index))
    }
    self.groups = groups
  }

  /// One pair for each index: two different images of one digit for an even index, target 1,
  /// and images of two digits for an odd one, target 0. As in the example, the index does not
  /// choose the images, and their pixels are 0...255.
  func batch(_ indices: [Int], using g: inout SeededGenerator) -> (
    first: Tensor<Float>, second: Tensor<Float>, targets: Tensor<Float>
  ) {
    var first: [Int32] = []
    var second: [Int32] = []
    var targets: [Float] = []
    for index in indices {
      let digit = Int.random(in: 0..<10, using: &g)
      let one = Int.random(in: 0..<groups[digit].count, using: &g)
      first.append(groups[digit][one])
      if index % 2 == 0 {
        var two = Int.random(in: 0..<groups[digit].count, using: &g)
        while two == one { two = Int.random(in: 0..<groups[digit].count, using: &g) }
        second.append(groups[digit][two])
        targets.append(1)
      } else {
        var other = Int.random(in: 0..<10, using: &g)
        while other == digit { other = Int.random(in: 0..<10, using: &g) }
        second.append(groups[other][Int.random(in: 0..<groups[other].count, using: &g)])
        targets.append(0)
      }
    }
    return (
      images.rows(first) * 255, images.rows(second) * 255,
      Tensor(shape: [indices.count], values: targets))
  }
}

// MARK: - Training

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("Siamese")
nonisolated(unsafe) var globalStep = 0
let environment = ProcessInfo.processInfo.environment
let epochs = environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 14
let stepLimit = environment["NABLA_STEPS"].flatMap { Int($0) } ?? .max
let (batchSize, testBatchSize, logInterval) = (64, 1000, 10)
let train = Pairs(loadMNIST("train"))
let test = Pairs(loadMNIST("t10k"))

var generator = SeededGenerator(seed: 1)
var model = SiameseNetwork(using: &generator)
var optimizer = Adadelta(for: model, learningRate: 1)
var order = Array(0..<train.count)
var testOrder = Array(0..<test.count)
let batches = (train.count + batchSize - 1) / batchSize

print("Using device: \(Compute.device)")
for epoch in 1...epochs {
  order.shuffle(using: &generator)
  var progress = ProgressBar("epoch \(epoch)/\(epochs)", total: min(batches, stepLimit))
  var losses: [Tensor<Float>] = []
  for step in 0..<min(batches, stepLimit) {
    let indices = Array(order[step * batchSize..<min((step + 1) * batchSize, train.count)])
    let (first, second, targets) = train.batch(indices, using: &generator)
    let count = [indices.count]
    let (loss, gradient) = lossAndGradient(at: model) {
      bceLoss($0(first, second, mode: .training).reshaped(to: count), targets)
    }
    losses.append(loss)
    optimizer.update(&model, with: gradient)
    if step % logInterval == 0 {
      progress.log(
        String(
          format: "Train Epoch: %d [%d/%d (%.0f%%)]\tLoss: %.6f", epoch, step * indices.count,
          train.count, 100 * Double(step) / Double(batches), loss.item()))
    }
    progress.advance(String(format: "loss %.4f", losses[max(losses.count - 8, 0)].item()))
    globalStep += 1
    if globalStep % 10 == 0 {
      board.scalar("loss/train", loss.item(), step: globalStep)
    }
  }

  testOrder.shuffle(using: &generator)
  var testLoss: Float = 0
  var correct = 0
  for start in stride(from: 0, to: test.count, by: testBatchSize) {
    let indices = Array(testOrder[start..<min(start + testBatchSize, test.count)])
    let (first, second, targets) = test.batch(indices, using: &generator)
    let output = model(first, second, mode: .inference).reshaped(to: [indices.count])
    // The example adds up each batch's mean and divides by the number of pairs.
    testLoss += bceLoss(output, targets).item()
    correct += zip(output.values, targets.values).filter { ($0 > 0.5) == ($1 == 1) }.count
  }
  print(
    String(
      format: "\nTest set: Average loss: %.4f, Accuracy: %d/%d (%.0f%%)\n",
      testLoss / Float(test.count), correct, test.count,
      100 * Double(correct) / Double(test.count)))
  optimizer.learningRate *= 0.7
}
