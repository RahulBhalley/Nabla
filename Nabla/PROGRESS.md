# Nabla progress log

What was built, what was run and what it printed. Newest entries go at the bottom.
Machine: Apple silicon Mac (arm64), macOS 27.2, official Swift 6.4.4 toolchain.

## 2027-01-01: Milestone 0, toolchain and spike

- Installed the swift.org 6.4.4 toolchain. Xcode's own compiler has no `_Differentiation`.
- `gradient(at: 3, of: x * x)` returned `6.0`.
- The `@Model` macro works with Swift's differentiation, including nested models.

Training run (`NablaDemo`, two linear layers learning `y = 2a - 3b`, gradient descent):

```text
step 0 loss 3.4059
step 100 loss 2.3181457e-13
step 200 loss 2.3181457e-13
step 300 loss 2.3181457e-13
predictions: [1.9999995, -2.9999993, -0.9999996, 0.9999999] targets: [2.0, -3.0, -1.0, 1.0]
```

## 2027-01-01: Milestone 1, CPU tensor

- Tensor with broadcasting, math, shape operations, reductions, matmul and softmax.
- A derivative rule for each differentiable operation, checked against finite differences.
- 18 tests passed in debug and release. A deliberately wrong sigmoid rule made them fail.
- Committed and pushed as `f0d989e6`.

## 2027-01-01: Milestone 2, layers, losses and optimizers

- Layers: `Dense`, `Embedding`, `Dropout`, `LayerNorm`, `Sequential`.
- Losses: mean squared error, softmax cross entropy, binary cross entropy.
- Optimizers: SGD with momentum, Adam, AdamW.
- 30 tests passed in debug and release.
- MNIST downloaded to `~/Library/Caches/Nabla/mnist`; all four checksums matched.

Training run (`scripts/swiftw run NablaMNIST -c release`): `Dense(784, 128, relu)` then
`Dense(128, 10)`, Adam with learning rate 0.001, batch size 128, seed 42, CPU only.

```text
epoch 1: loss 0.35790393, test accuracy 94.58%, training took 16.273969375 seconds
epoch 2: loss 0.16014692, test accuracy 96.36%, training took 16.525342834 seconds
epoch 3: loss 0.11390742, test accuracy 96.82%, training took 16.049848292 seconds
epoch 4: loss 0.08901335, test accuracy 97.21%, training took 16.081258 seconds
epoch 5: loss 0.07186152, test accuracy 97.41%, training took 16.267559917 seconds
```

Reading it: accuracy is normal for a network this size. Speed is slow, about 35 ms per batch
(about 3,700 images a second), because the CPU matrix multiply is a plain loop that has not
been tuned.

## 2027-01-01: Documentation

- Added [API.md](API.md).
- Removed the old `docs/DifferentiableProgramming.md`, its images, and the README's Swift for
  TensorFlow section.

## 2027-01-01: Repository renamed

- `RahulBhalley/s4tf` is now `RahulBhalley/Nabla`; GitHub redirects the old address.
- The local folder is `~/Developer-Local/Nabla`, with a link left at `~/Developer-Local/s4tf`.
- 30 tests passed after a clean rebuild from the new path.
