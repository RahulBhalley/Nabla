// The DCGAN from github.com/pytorch/examples (dcgan/main.py), with its `--dataset mnist`
// settings: 64x64 images, batch 64, nz 100, ngf 64, ndf 64, Adam(0.0002, betas 0.5 and 0.999).
//
//   scripts/fetch-mnist            # once
//   scripts/swiftw run NablaDCGAN -c release
//
// NABLA_EPOCHS (default 25) and NABLA_OUTPUT (default ./dcgan-output) change the run.
// NABLA_STEPS stops each epoch early, for a quick try.
import ExampleSupport
import Foundation
import Nabla

useGPUByDefault()

let (nz, ngf, ndf, nc, imageSize, batchSize) = (100, 64, 64, 1, 64, 64)

@Model
struct Generator: Layer {
  var up1: ConvTranspose
  var up2: ConvTranspose
  var up3: ConvTranspose
  var up4: ConvTranspose
  var up5: ConvTranspose
  var norm1: BatchNorm
  var norm2: BatchNorm
  var norm3: BatchNorm
  var norm4: BatchNorm

  init(using g: inout SeededGenerator) {
    func up(_ inputs: Int, _ outputs: Int, stride: Int, padding: Int) -> ConvTranspose {
      var layer = ConvTranspose(
        inputs: inputs, outputs: outputs, size: [4, 4], stride: stride, padding: padding, using: &g)
      layer.weight = .randomNormal(layer.weight.shape, standardDeviation: 0.02, using: &g)
      return layer
    }
    up1 = up(nz, ngf * 8, stride: 1, padding: 0)
    up2 = up(ngf * 8, ngf * 4, stride: 2, padding: 1)
    up3 = up(ngf * 4, ngf * 2, stride: 2, padding: 1)
    up4 = up(ngf * 2, ngf, stride: 2, padding: 1)
    up5 = up(ngf, nc, stride: 2, padding: 1)
    func norm(_ channels: Int) -> BatchNorm {
      var layer = BatchNorm(channels: channels)
      layer.scale = Tensor<Float>.randomNormal([channels], standardDeviation: 0.02, using: &g)
        + Tensor(1)
      return layer
    }
    (norm1, norm2, norm3, norm4) = (norm(ngf * 8), norm(ngf * 4), norm(ngf * 2), norm(ngf))
  }

  /// `[batch, 1, 1, nz]` noise to `[batch, 64, 64, nc]` images in -1...1.
  @differentiable(reverse)
  func callAsFunction(_ noise: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    var x = norm1(up1(noise), mode: mode).relu()  // 4x4
    x = norm2(up2(x), mode: mode).relu()  // 8x8
    x = norm3(up3(x), mode: mode).relu()  // 16x16
    x = norm4(up4(x), mode: mode).relu()  // 32x32
    return up5(x).tanh()  // 64x64
  }
}

@Model
struct Discriminator: Layer {
  var down1: Conv2D
  var down2: Conv2D
  var down3: Conv2D
  var down4: Conv2D
  var down5: Conv2D
  var norm2: BatchNorm
  var norm3: BatchNorm
  var norm4: BatchNorm

  init(using g: inout SeededGenerator) {
    func down(_ inputs: Int, _ outputs: Int, stride: Int, padding: Int) -> Conv2D {
      var layer = Conv2D(
        inputs: inputs, outputs: outputs, size: 4, stride: stride, padding: padding, using: &g)
      layer.weight = .randomNormal(layer.weight.shape, standardDeviation: 0.02, using: &g)
      return layer
    }
    down1 = down(nc, ndf, stride: 2, padding: 1)
    down2 = down(ndf, ndf * 2, stride: 2, padding: 1)
    down3 = down(ndf * 2, ndf * 4, stride: 2, padding: 1)
    down4 = down(ndf * 4, ndf * 8, stride: 2, padding: 1)
    down5 = down(ndf * 8, 1, stride: 1, padding: 0)
    func norm(_ channels: Int) -> BatchNorm {
      var layer = BatchNorm(channels: channels)
      layer.scale = Tensor<Float>.randomNormal([channels], standardDeviation: 0.02, using: &g)
        + Tensor(1)
      return layer
    }
    (norm2, norm3, norm4) = (norm(ndf * 2), norm(ndf * 4), norm(ndf * 8))
  }

  /// The probability that each image is real.
  @differentiable(reverse)
  func callAsFunction(_ images: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    var x = down1(images).leakyRelu(slope: 0.2)  // 32x32
    x = norm2(down2(x), mode: mode).leakyRelu(slope: 0.2)  // 16x16
    x = norm3(down3(x), mode: mode).leakyRelu(slope: 0.2)  // 8x8
    x = norm4(down4(x), mode: mode).leakyRelu(slope: 0.2)  // 4x4
    return down5(x).sigmoid().flattened(from: 0)
  }
}

// The PyTorch layers have no bias: a zero gradient keeps Nabla's at zero.
func dropBiases(_ g: inout Generator.TangentVector) {
  g.up1.bias = .zeros([ngf * 8])
  g.up2.bias = .zeros([ngf * 4])
  g.up3.bias = .zeros([ngf * 2])
  g.up4.bias = .zeros([ngf])
  g.up5.bias = .zeros([nc])
}

func dropBiases(_ g: inout Discriminator.TangentVector) {
  g.down1.bias = .zeros([ndf])
  g.down2.bias = .zeros([ndf * 2])
  g.down3.bias = .zeros([ndf * 4])
  g.down4.bias = .zeros([ndf * 8])
  g.down5.bias = .zeros([1])
}

/// The loss for `output` against `label`, and its gradient.
func criterion(_ output: Tensor<Float>, _ label: Float) -> (Tensor<Float>, Tensor<Float>) {
  let target = Tensor<Float>(shape: output.shape, repeating: label)
  let (loss, back) = valueWithPullback(at: output) { bceLoss($0, target) }
  return (loss, back(Tensor(1)))
}

func mean(_ x: Tensor<Float>) -> Float { x.mean().item() }

// MARK: - Training

setvbuf(stdout, nil, _IOLBF, 0)
nonisolated(unsafe) let board = try Board("DCGAN")
nonisolated(unsafe) var globalStep = 0
let environment = ProcessInfo.processInfo.environment
let epochs = environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 25
let stepLimit = environment["NABLA_STEPS"].flatMap { Int($0) } ?? .max
let output = try outputDirectory("dcgan-output")
// Kept at 28x28; each batch is resized to 64x64 and scaled to -1...1, as the example does.
let digits = loadMNIST("train").inputs * 2 - Tensor(1)

var generator = SeededGenerator(seed: 999)
var netG = Generator(using: &generator)
var netD = Discriminator(using: &generator)
var optimizerD = Adam(for: netD, learningRate: 0.0002, beta1: 0.5)
var optimizerG = Adam(for: netG, learningRate: 0.0002, beta1: 0.5)
let fixedNoise = Tensor<Float>.randomNormal([batchSize, 1, 1, nz], using: &generator)

var order = (0..<Int32(60000)).map { $0 }
let batches = (order.count + batchSize - 1) / batchSize
print("device: \(Compute.device), \(batches) batches per epoch")
let clock = ContinuousClock()

/// The losses of a few steps ago, which are ready, so that showing them does not wait.
var recent: [(Tensor<Float>, Tensor<Float>)] = []

for epoch in 0..<epochs {
  order.shuffle(using: &generator)
  let started = clock.now
  var progress = ProgressBar("epoch \(epoch + 1)/\(epochs)", total: min(batches, stepLimit))
  for i in 0..<min(batches, stepLimit) {
    let ids = Array(order[i * batchSize..<min((i + 1) * batchSize, order.count)])
    let real = digits.rows(ids)
      .upsampled(to: [imageSize, imageSize], mode: .linear())

    // (1) Update D: maximize log(D(x)) + log(1 - D(G(z))).
    let (realOutput, realBack) = valueWithPullback(at: netD) { $0(real, mode: .training) }
    let (errorReal, realSlope) = criterion(realOutput, 1)
    var gradientD = realBack(realSlope)

    let noise = Tensor<Float>.randomNormal([ids.count, 1, 1, nz], using: &generator)
    let (fake, generatorBack) = valueWithPullback(at: netG) { $0(noise, mode: .training) }
    let (fakeOutput, fakeBack) = valueWithPullback(at: netD) { $0(fake, mode: .training) }
    let (errorFake, fakeSlope) = criterion(fakeOutput, 0)
    gradientD += fakeBack(fakeSlope)
    dropBiases(&gradientD)
    optimizerD.update(&netD, with: gradientD)

    // (2) Update G: maximize log(D(G(z))), through the updated D.
    let (judged, imagesBack) = valueWithPullback(at: fake) { netD($0, mode: .training) }
    let (errorG, judgedSlope) = criterion(judged, 1)
    var gradientG = generatorBack(imagesBack(judgedSlope))
    dropBiases(&gradientG)
    optimizerG.update(&netG, with: gradientG)

    let errorD = errorReal + errorFake
    recent.append((errorD, errorG))
    if recent.count > 8 { recent.removeFirst() }
    progress.advance(
      String(format: "Loss_D %.3f Loss_G %.3f", recent[0].0.item(), recent[0].1.item()))
    globalStep += 1
    if globalStep % 10 == 0 {
      board.scalar("loss/discriminator", errorD.item(), step: globalStep)
      board.scalar("loss/generator", errorG.item(), step: globalStep)
    }
    if i % 100 == 0 {
      progress.log(
        String(
          format: "[%d/%d][%d/%d] Loss_D: %.4f Loss_G: %.4f D(x): %.4f D(G(z)): %.4f / %.4f",
          epoch, epochs, i, batches, errorD.item(), errorG.item(), mean(realOutput),
          mean(fakeOutput), mean(judged)))
      try saveImages(
        real, to: output.appending(path: "real_samples.png"), normalize: true)
      try saveImages(
        netG(fixedNoise, mode: .training),
        to: output.appending(path: String(format: "fake_samples_epoch_%03d.png", epoch)),
        normalize: true)
    }
  }
  try netG.saveWeights(to: output.appending(path: "netG.weights"))
  try netD.saveWeights(to: output.appending(path: "netD.weights"))
  try saveImages(
    netG(fixedNoise),
    to: output.appending(path: String(format: "fake_samples_end_%03d.png", epoch)),
    normalize: true)
  let sample = netG(fixedNoise.slice(0..<1))
  board.image("sample", (sample.reshaped(to: [imageSize, imageSize, nc]) + Tensor(1)) * Tensor(0.5), step: epoch)
  print("epoch \(epoch) took \(clock.now - started)")
}
