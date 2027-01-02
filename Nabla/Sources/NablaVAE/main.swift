// github.com/pytorch/examples/vae: a variational autoencoder on MNIST with a 20 number code.
//
//   scripts/swiftw run NablaVAE -c release      # NABLA_EPOCHS, default 10
import ExampleSupport
import Foundation
import Nabla

useGPUByDefault()

@Model
struct VAE {
  var fc1: Dense
  var fc21: Dense
  var fc22: Dense
  var fc3: Dense
  var fc4: Dense

  @differentiable(reverse)
  func decode(_ z: Tensor<Float>) -> Tensor<Float> {
    fc4(fc3(z, mode: .training).relu(), mode: .training).sigmoid()
  }

  /// Reconstruction error plus KL divergence, summed over the batch.
  /// `noise` is the standard normal draw of the reparameterisation.
  @differentiable(reverse, wrt: self)
  func loss(_ x: Tensor<Float>, noise: Tensor<Float>) -> Tensor<Float> {
    let h = fc1(x, mode: .training).relu()
    let mu = fc21(h, mode: .training)
    let logvar = fc22(h, mode: .training)
    let z = mu + (logvar * Tensor(0.5)).exp() * withoutDerivative(at: noise)
    let reconstruction = bceLoss(decode(z), withoutDerivative(at: x), reduction: .sum)
    let one = withoutDerivative(at: Tensor<Float>(1))
    let divergence = (one + logvar - mu * mu - logvar.exp()).sum() * Tensor(-0.5)
    return reconstruction + divergence
  }
}

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("VAE")
nonisolated(unsafe) var globalStep = 0
let epochs = ProcessInfo.processInfo.environment["NABLA_EPOCHS"].flatMap { Int($0) } ?? 10
let train = loadMNIST("train")
let test = loadMNIST("t10k")
let output = try outputDirectory("vae-output")

var generator = SeededGenerator(seed: 1)
var model = VAE(
  fc1: Dense(inputs: 784, outputs: 400, using: &generator),
  fc21: Dense(inputs: 400, outputs: 20, using: &generator),
  fc22: Dense(inputs: 400, outputs: 20, using: &generator),
  fc3: Dense(inputs: 20, outputs: 400, using: &generator),
  fc4: Dense(inputs: 400, outputs: 784, using: &generator))
var optimizer = Adam(for: model, learningRate: 0.001)
var loader = DataLoader(train, batchSize: 128, seed: 1)
var testLoader = DataLoader(test, batchSize: 128, shuffle: false)
let clock = ContinuousClock()

func flat(_ images: Tensor<Float>) -> Tensor<Float> {
  images.reshaped(to: [images.shape[0], 784])
}
nonisolated(unsafe) var noiseGenerator = SeededGenerator(seed: 2)
func noise(_ count: Int) -> Tensor<Float> {
  .randomNormal([count, 20], using: &noiseGenerator)
}

print("device: \(Compute.device)")
for epoch in 1...epochs {
  let started = clock.now
  var losses: [Tensor<Float>] = []
  var progress = ProgressBar("epoch \(epoch)/\(epochs)", total: (train.count + 127) / 128)
  for (images, _) in loader.epoch() {
    let x = flat(images)
    let draw = noise(x.shape[0])
    let (loss, gradient) = lossAndGradient(at: model) { $0.loss(x, noise: draw) }
    optimizer.update(&model, with: gradient)
    losses.append(loss)
    progress.advance(
      String(format: "loss %.2f", losses[max(losses.count - 8, 0)].item() / 128))
    globalStep += 1
    if globalStep % 10 == 0 {
      board.scalar("loss/train", loss.item() / Float(x.shape[0]), step: globalStep)
    }
  }
  let testLosses = testLoader.epoch().map { images, _ in
    let x = flat(images)
    return model.loss(x, noise: noise(x.shape[0]))
  }
  let testLoss = Array(testLosses).reduce(Float(0)) { $0 + $1.item() }
  board.scalar("loss/test", testLoss / Float(test.count), step: epoch)
  board.histogram("encoder/weight", model.fc1.weight, step: epoch)
  print(
    "epoch \(epoch): train loss \(losses.reduce(0) { $0 + $1.item() } / Float(train.count)), test loss",
    "\(testLoss / Float(test.count)), \(clock.now - started)")
}

// Eight test digits above their reconstructions, then 64 digits from random codes.
let first = flat(test.inputs.slice(0..<8))
let h = model.fc1(first).relu()
let rebuilt = model.decode(model.fc21(h))
try saveImages(
  first.concatenated(with: rebuilt).reshaped(to: [16, 28, 28, 1]),
  to: output.appending(path: "reconstruction.png"))
try saveImages(
  model.decode(noise(64)).reshaped(to: [64, 28, 28, 1]), to: output.appending(path: "sample.png"))
