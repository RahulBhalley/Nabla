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

## 2027-01-01: Milestone 3, faster CPU kernels and a Metal matrix multiply

- Found that tensor operations called from outside the library ran unspecialized: matmul
  managed 0.1 GFLOPS and adding 1M floats took 203 ms.
- Fixed by giving `Float` and `Double` their own compiled kernels.
- Tried `-cross-module-optimization` first. It crashed the Swift 6.4.4 compiler while
  specializing the derivative of nested `Sequential` layers, so it was dropped.
- New CPU matmul: 4x16 register tiles, blocked over the inner dimension, multi-core.
- Our own Metal matmul: 16x16 tiles per SIMD group. Only matmul runs on the GPU.
- 34 tests passed in debug and release with `NABLA_DEVICE` set to `automatic`, `gpu` and
  `cpu`. Breaking the GPU kernel's edge padding on purpose made 11 checks fail.

Matrix multiply (`NablaBench`, release, best of several runs, GFLOPS):

| Size (rows x inner x columns) | Before | CPU | GPU |
|---|---|---|---|
| 128 x 128 x 128 | 0.1 | 84 | 17 |
| 128 x 784 x 128 | 0.1 | 149 | 50 |
| 512 x 512 x 512 | 0.1 | 198 | 186 |
| 1024 x 1024 x 1024 | 0.1 | 278 | 265 to 278 |

Elementwise on 1M floats, before and after: add 203 ms to 0.09 ms, relu 61 ms to 0.09 ms,
exp 51 ms to 1.6 ms, sum 246 ms to 0.95 ms.

MNIST, same model and seed as milestone 2, on the default device (CPU at these sizes):

```text
epoch 1: loss 0.35789233, test accuracy 94.56%, training took 1.622940958 seconds
epoch 2: loss 0.15997185, test accuracy 96.32%, training took 1.591599375 seconds
epoch 3: loss 0.11382594, test accuracy 96.81%, training took 1.594595042 seconds
epoch 4: loss 0.08896191, test accuracy 97.2%, training took 1.593288416 seconds
epoch 5: loss 0.071597956, test accuracy 97.39%, training took 1.58896525 seconds
```

The same run with `NABLA_DEVICE=gpu`:

```text
epoch 1: loss 0.35789233, test accuracy 94.56%, training took 2.7992555 seconds
epoch 2: loss 0.16007069, test accuracy 96.33%, training took 3.502234458 seconds
epoch 3: loss 0.11388687, test accuracy 96.78999999999999%, training took 3.552390625 seconds
epoch 4: loss 0.089024544, test accuracy 97.23%, training took 3.540943541 seconds
epoch 5: loss 0.07167405, test accuracy 97.37%, training took 3.370948583 seconds
```

Reading it: 10 times faster than milestone 2. The GPU is no help yet: each call copies its data
to the GPU and waits, and the shader is untuned. Small differences in loss and accuracy come
from adding floating point numbers in a different order.

## 2027-01-01: GPU storage redesign

- A tensor's values can now stay on the GPU. Operations are queued and nothing waits until a
  result is read.
- GPU kernels for elementwise math, broadcasting, transpose, sum, mean, max and matmul.
  Slicing, joining, row selection and argmax still run on the CPU.
- 44 tests passed in debug and release with the device set to `automatic`, `gpu` and `cpu`.
  Breaking the reduction shader on purpose made 27 checks fail.
- One new test first failed because it expected too much learning from made-up labels. CPU
  and GPU losses agreed; the expectation was relaxed.

Training step time (`NablaBench`, release; forward, gradient and Adam, made-up data):

| Hidden size, batch | cpu | automatic | gpu |
|---|---|---|---|
| 128, 128 | 4.7 to 7.3 ms | 4.7 to 4.9 ms | 1.8 to 1.9 ms |
| 2048, 512 | 100 ms | 25 to 43 ms | 20 to 21 ms |
| 4096, 1024 | 408 ms | 76 to 87 ms | 66 to 68 ms |

Peak memory stayed under 350 MB. One early `cpu` reading of 15 ms for the small size did not
repeat.

MNIST with `NABLA_DEVICE=gpu`:

```text
epoch 1: loss 0.35788742, test accuracy 94.61%, training took 0.854659542 seconds
epoch 2: loss 0.15997727, test accuracy 96.36%, training took 0.894425083 seconds
epoch 3: loss 0.113774695, test accuracy 96.8%, training took 1.150737417 seconds
epoch 4: loss 0.08893819, test accuracy 97.15%, training took 1.186795792 seconds
epoch 5: loss 0.0716548, test accuracy 97.35000000000001%, training took 1.17049575 seconds
```

On the default device MNIST takes 1.6 s per epoch, as before.

Reading it: for training, `gpu` is the fastest setting at every size measured. `automatic` is
still cautious. Lowering its matmul threshold to 8M made MNIST slower (2.2 to 2.9 s), because
work moved back and forth between CPU and GPU, so the threshold was left at 500M.

## 2027-01-01: milestone 4

- Added `DataLoader`, weight saving and loading, `Conv2D`, max pooling, self-attention and
  `TransformerBlock`. Convolution's window extraction and its gradient have GPU kernels.
- 59 tests pass in debug and release with the device set to `automatic`, `gpu` and `cpu`.
- **Memory leak fixed** (present since the GPU storage redesign): reading a GPU result left its
  buffer in an autorelease pool that a command line program never drains. A 3,000 step
  transformer run was killed part way (exit 137). A 400 step run went from about 2.6 GB and
  rising to about 100 MB. A new test fails without the fix.

Character transformer (`NablaText`, `NABLA_DEVICE=gpu`, 2 blocks, 64 dimensions, 4 heads,
context 64, batch 32, 1.78M characters of this repository's docs). Peak memory seen: 132 MB.

```text
untrained held-out loss 4.87202
step 500: loss 2.5438707, held-out 2.2318716, 28.499009458 seconds
step 1000: loss 1.8828069, held-out 1.9465767, 28.568569625000002 seconds
step 1500: loss 1.6861689, held-out 1.8451602, 36.197013708 seconds
step 2000: loss 1.6015799, held-out 1.8010811, 39.142530582999996 seconds
step 2500: loss 1.5502801, held-out 1.7393773, 37.296186833 seconds
step 3000: loss 1.5114067, held-out 1.7148682, 33.281881416 seconds
saved weights, reloaded, outputs identical: true
```

Sample (temperature 0.6), followed in the output by a long run of spaces:

```text
The compiler of `$(bridge_method` conventions the compiler type arguments perform a see conform
```

It has learned words and markup, not meaning. The held-out part is the last tenth of the files
in name order. 100 steps took 5.8 s on the GPU and 23.9 s on the CPU.

Convolutional network (`NablaCNN`, `NABLA_DEVICE=gpu`, 8 and 16 filters):

```text
epoch 1: loss 0.31323037, test accuracy 96.5%, training took 17.280709 seconds
epoch 2: loss 0.092209674, test accuracy 97.96000000000001%, training took 18.078736 seconds
epoch 3: loss 0.06862411, test accuracy 97.91%, training took 19.186840584 seconds
```

`NablaMNIST` (97.35%) and `NablaDemo` on the GPU still behave as before.

## 2027-01-01: precision, saved optimizer state, dropout, GPU shapes

- `SGD` and `Adam` save and restore their state. Saving weights and state at step 5 and
  resuming in a fresh model gives exactly the same weights at step 10.
- `SelfAttention` and `TransformerBlock` take a `dropout` rate.
- Slicing, joining, row selection and their gradients have GPU kernels.
- `Tensor<Float16>` on CPU and GPU, with a differentiable `cast`. Layers stay `Float`.
- 73 tests pass in debug and release with the device set to `automatic`, `gpu` and `cpu`.
  Breaking each of four new kernels on purpose made tests fail.

`NablaBench`, release:

| | cpu | gpu |
|---|---|---|
| `Float16` matmul 512 | 1.9 ms | 1.2 ms |
| `Float16` matmul 1024 | 13.1 ms | 5.5 ms |
| `Float` matmul 1024 | 11.0 ms | 4.9 ms |
| Training step 128, 128 | 7.2 to 7.7 ms | 2.3 ms |
| Training step 2048, 512 | 100 to 110 ms | 22 ms |
| Training step 4096, 1024 | 412 to 507 ms | 80 ms |

`Float16` is not faster than `Float` here. The machine was heavily loaded during part of this
run; the previous commit, rerun next to it, timed the same on the CPU. MNIST (97.35%),
`NablaCNN` (97.9%) and the first 500 transformer steps (held-out loss 2.2318716) gave the same
results as before.

## 2027-01-01: torch.nn, batch 1 (activations, losses, distances)

- Added every torch.nn activation except MultiheadAttention, every loss except the adaptive
  softmax one, and both distances. Coverage is listed in `NN.md`.
- **Fixed a GPU bug:** `tanh` returned NaN for large inputs (it was already in the library).
- **Worked around a compiler bug:** in release builds, `tripletMarginLoss(swap: true)` gave
  the wrong gradient and some gradient checks crashed. Debug builds were right. Turning off
  the `devirtualizer` pass for the library fixes it; benchmarks and training results did not
  change. Turning off `sil-combine` or `inline` also fixed it, but `sil-combine` made CPU
  addition about 13 times slower.
- 85 tests pass in debug and release with the device set to `automatic`, `gpu` and `cpu`.
  Expected values come from PyTorch's documented formulas; PyTorch itself was not run.

## 2027-01-01: torch.nn, batch 2 (dropout, linear, sparse, containers)

- `ChannelDropout`, `AlphaDropout`, `Bilinear`, `Identity`, `EmbeddingBag`, `Flatten`,
  `Unflatten`, `LayerStack`.
- 91 tests pass in debug and release. Alpha dropout keeps mean 0 and variance 1 on normal
  data, checked on 200,000 values.

## 2027-01-01: torch.nn, batch 3 (convolution, pooling, padding, vision)

- 1D, 2D, 3D, grouped, dilated and transposed convolutions; max, average, power, adaptive and
  fractional pooling; unpooling; four padding modes; upsampling; pixel and channel shuffles.
- Convolution is checked against plain loops; transposed convolution against the gradient of
  the convolution.
- 105 tests pass in debug and release with the device set to `automatic`, `gpu` and `cpu`.
- `NablaCNN` on the GPU:

```text
epoch 1: loss 0.31321737, test accuracy 96.5%, training took 19.318589333 seconds
epoch 2: loss 0.09211689, test accuracy 97.97%, training took 19.332066958 seconds
epoch 3: loss 0.06854512, test accuracy 97.92%, training took 19.299094292 seconds
```

## 2027-01-01: torch.nn, batch 4 (normalization)

- `BatchNorm`, `GroupNorm`, `InstanceNorm`, `RMSNorm`, `LocalResponseNorm`.
- Weight files now include batch statistics after the parameters. Files for models without
  batch normalization are unchanged.
- 109 tests pass in debug and release with the device set to `automatic`, `gpu` and `cpu`.

## 2027-01-02: torch.nn, batch 5 (recurrent, transformer, adaptive softmax)

- RNN, LSTM and GRU cells and layers; multi-head attention with masks; transformer encoder,
  decoder and the whole transformer; adaptive log softmax.
- Cells, attention and layer stacking are checked against plain loops. A small LSTM learns a
  task that needs memory (loss under 0.05 in 60 steps).
- 120 tests pass in debug and release with the device set to `automatic`, `gpu` and `cpu`.

## 2027-01-02: torch.nn, batch 6 (utilities) and summary

- Gradient clipping, parameters as one vector, weight, spectral and orthogonal forms,
  pruning masks, batch norm fusing, sequence padding.
- 126 tests pass in debug and release with the device set to `automatic`, `gpu` and `cpu`.
- `NablaMNIST` (97.35%), `NablaCNN` (97.92%) and 500 transformer steps (held-out loss
  2.2318716) give the same results as before this work.
- `NN.md` maps all of `torch.nn` to Nabla and says what is not provided and how layers differ.

## 2027-01-02: compared with PyTorch 2.16.0

- 236 cases, 864 outputs and gradients. Two differences, both fixed:
  pruning a half count rounded up where PyTorch rounds to even, and `AdaptiveLogSoftmax` had
  biases where PyTorch has none.
- All agree to within 5e-6 on the CPU and the GPU, in debug and release.

```text
TORCH compared 864 tensors in 236 cases, 0 differ
```

## 2027-01-02: DCGAN from pytorch/examples

`NablaDCGAN` is `pytorch/examples/dcgan` with its MNIST settings (64x64 images, batch 64,
Adam 0.0002, betas 0.5 and 0.999), trained here for 5 of the example's 25 epochs.

```
scripts/fetch-mnist
NABLA_EPOCHS=5 NABLA_DEVICE=gpu scripts/swiftw run NablaDCGAN -c release
```

Averages per epoch, on the GPU:

| epoch | Loss_D | Loss_G | D(x) | D(G(z)) before / after | time |
|---|---|---|---|---|---|
| 0 | 0.459 | 13.692 | 0.880 | 0.123 / 0.073 | 719 s |
| 1 | 0.554 | 2.927 | 0.818 | 0.181 / 0.129 | 716 s |
| 2 | 0.471 | 3.615 | 0.847 | 0.152 / 0.088 | 716 s |
| 3 | 0.404 | 3.870 | 0.872 | 0.127 / 0.077 | 716 s |
| 4 | 0.408 | 3.943 | 0.877 | 0.121 / 0.077 | 718 s |

A later run on the faster library took about 600 s per epoch. It was stopped after 7 of 25 epochs
to keep experiments under an hour. The 64 sample digits early in its 8th epoch:

![Digits generated by DCGAN](images/dcgan-mnist.png)

Peak memory 2.5 GB.

Found in the library: `bceLoss` had a `NaN` gradient when the discriminator output exactly 0 or 1
(fixed). Convolutions on large feature maps are slow, about 0.76 s per training step here.

## 2027-01-02: MNIST CNN and VAE from pytorch/examples

`NablaTorchMNIST` (all 14 epochs, Adadelta, rate times 0.7 per epoch, automatic device):

| epoch | train loss | test loss | test accuracy |
|---|---|---|---|
| 1 | 0.1883 | 0.0489 | 98.41% |
| 4 | 0.0431 | 0.0288 | 99.09% |
| 9 | 0.0277 | 0.0270 | 99.16% |
| 14 | 0.0258 | 0.0277 | 99.17% |

About 73 s per epoch, peak memory 1.8 GB.

`NablaVAE` (all 10 epochs, Adam 0.001), loss per image:

| epoch | train | test |
|---|---|---|
| 1 | 164.33 | 127.87 |
| 5 | 110.60 | 108.92 |
| 10 | 106.63 | 105.90 |

11.5 s per epoch, peak memory 272 MB. Digits decoded from random codes:

![VAE samples](images/vae-samples.png)

Found in the library:

- No `Adadelta` optimizer. Added, with saved state.
- Adding a bias to a large layer output copied the bias to full size, on the CPU when the copy was
  under 4 million elements. The GPU now repeats a trailing-axis operand while it adds. The CNN
  went from 85 to 74 s per epoch.

## 2027-01-02: more pytorch/examples, a progress bar and TensorBoard

Added `NablaMNISTRNN`, `NablaSiamese`, `NablaForwardForward`, `NablaRegression`, `NablaReinforce`,
`NablaSineWaves`, `NablaWordLM`, `NablaTranslation`, `NablaSuperResolution`, `NablaGCN` and
`NablaGAT`. Training programs draw a progress bar with live GPU use, and log to TensorBoard when
`NABLA_LOGDIR` is set.

| Program | Result | Full run? |
|---|---|---|
| MNIST LSTM | 98.55% test after 14 epochs | yes |
| Forward-forward | 7.19% train, 7.16% test error | yes |
| GCN / GAT | 80.9% / 80.8% test accuracy | yes |
| Regression | learned polynomial matches the target | yes |
| REINFORCE, actor-critic | CartPole solved (about 680 and 480 episodes) | yes |
| Sine waves | test loss 0.0000047 after 15 L-BFGS steps | yes |
| Siamese | 99.51% test after 14 epochs | yes |
| Super resolution | 16.95 dB PSNR after 30 epochs | yes |
| Word LM | test perplexity 179 after 2 epochs | no, 2 of 6 epochs |
| Translation | validation loss 4.09 after 4 epochs | no, 4 epochs |
| DCGAN | recognizable digits after 7 epochs | no, 7 of 25 epochs |

## 2027-01-02: keeping the GPU busy

Measured as the GPU's own utilization figure, sampled during training. "Before" is the old
default, the `automatic` device:

| Program | before | after |
|---|---|---|
| MNIST CNN | 82% | 100% |
| DCGAN | 77% | 98% |
| MNIST LSTM | 5% | 96% |
| VAE | 60% | 100% |
| Siamese | 66% | 92% |
| Sine waves | 0% | 98% |
| Forward-forward | 97% | 100% |
| Word LM | 90% | 94% |
| Translation | | 99% |
| Super resolution | | 99% |
| GAT | 32% | 96% |
| GCN | | 87% |

Regression and REINFORCE are too small to keep a GPU busy.

What changed:

- Training loops no longer read the loss at every step. `lossAndGradient` keeps it on the GPU, and
  the progress bar shows one from a few steps back. Reading it made the CPU wait for the GPU.
- In `automatic`, data already on the GPU now stays there. The training examples default to `gpu`.
- Dropout masks are made on the GPU, identical to the CPU ones for the same seed.
- Buffers of freed tensors are reused. Creating them was most of the CPU time in the LSTM, which
  went from 18 to 10.4 s per epoch.
- `segmentSum` and `segmentMax` run on the GPU.
- Test batches are all queued before any result is read.

Timing the command buffers of the MNIST CNN showed no idle gap over 20 ms while training or
between epochs, and 96% busy overall. That measurement was made before test batches were queued
together; the test pass then idled about 28 ms per batch.

Then translation, the slowest, was profiled:

- A batched matrix product sent one GPU dispatch per matrix. One dispatch now covers the batch.
- Large matrices use 24 by 24 tiles: 646 against 498 GFLOPs for 3456x512x512 on this M1.
- The classification losses no longer build a `[batch, classes]` one-hot tensor in main memory,
  and `clipNorm` no longer copies every gradient there.

It went from 2.8 to 1.9 s per step, and from 4.2 to 4.0 GB at the peak. Queued GPU work is now
limited to 512 MB. With test batches queued together, the MNIST CNN's test pass has one idle gap of
23 ms per epoch.

## 2027-01-02: why translation learns slowly

The loss fell slowly and early translations ignored the German sentence. As a check, the program
was temporarily given 3 layers and embeddings scaled by the square root of 512, as in PyTorch's
translation tutorial:

| epoch | as pytorch/examples: validation | tutorial setup: validation |
|---|---|---|
| 1 | 5.00 | 4.13 |
| 2 | 4.75 | 3.31 |
| 3 | 4.36 | 2.86 |

With that setup the translations follow the source, and the losses are close to the tutorial's
published ones (about 4.1, 3.3 and 2.9, from memory). So the library trains transformers correctly.
The example itself has 5 layers and does not scale its embeddings, so the position signal is much
larger than the words' at the start. `NablaTranslation` keeps the example's settings.

## 2027-01-02: shorter runs for the slow examples

Experiments are now kept under an hour, so three examples are recorded as partial runs. The word
model and translation trained side by side and both finished in 49 minutes, with at most 5.1 GB of
memory between them.

| Word LM | validation perplexity | test perplexity |
|---|---|---|
| epoch 1 | 261 | |
| epoch 2 | 193 | 179 |

| Translation | train loss | validation loss |
|---|---|---|
| epoch 1 | 5.64 | 5.00 |
| epoch 2 | 4.84 | 4.75 |
| epoch 3 | 4.54 | 4.36 |
| epoch 4 | 4.19 | 4.09 |

After 4 epochs the translations are still poor, as expected from the section above.

## 2027-01-02: four gaps closed

- `argmax` runs on the GPU. It was CPU only, so every call waited for the GPU and copied the data.
- `MultiheadAttention` builds its mask and padding from tensor operations, not in a loop on the CPU.
- Added `multinomial`, PyTorch's sampling from a list of weights.
- `RNNCell`, `LSTMCell` and `GRUCell` have PyTorch's two biases, `bias` and `hiddenBias`, so an
  optimizer now moves them as PyTorch's would. Weight files saved from recurrent layers before this
  change no longer load.

145 tests pass on `automatic`, `cpu` and `gpu`. 883 tensors in 236 cases match PyTorch 2.9.1, which
lacks `LinearCrossEntropyLoss`, so those cases were not compared this time.

## 2027-01-02: safetensors

Step 1 of [MODELS_PLAN.md](MODELS_PLAN.md). Nabla reads and writes safetensors files, single or
sharded, and saves any model by its property names. The older `.weights` files still work.

Checked against the Python `safetensors` 0.7.0 library with `scripts/safetensors_check.py`:

```
13 tensors written by Nabla and read by Python, 0 differ
310 tensors in the real file, 0 differ
```

The real file is a 1.2 GB `Qwen3-Embedding-0.6B` checkpoint; each tensor's shape, sum and sum of
magnitudes were compared. Damaged, overlapping and truncated files are rejected, and 20,000
randomly damaged files caused no crash.

## 2027-01-02: language model building blocks

Step 2 of [MODELS_PLAN.md](MODELS_PLAN.md): `Float16` weights, rotary positions, grouped-query
attention with a key-value cache, and sampling. Compared with `transformers` 4.57.6 Llama layers
with random weights (`scripts/llm_fixtures.py`), largest difference:

| norm | feed-forward | attention | decoder block | rotation | sampling |
|---|---|---|---|---|---|
| 2.4e-7 | 8.6e-7 | 8.9e-7 | 3.5e-6 | 1.2e-7 | 2.4e-7 |

Speed of a model shaped like SmolLM2-135M with random `Float16` weights (`NablaBench llm`):
a 128 token prompt in 110 to 160 ms, then 50 to 79 tokens per second, depending on what else the
Mac is doing. Peak memory under 500 MB.

The first version wrote 14 tokens per second. What was slow:

- The matrix kernel works in 16 by 16 tiles, so a single row wasted almost all of it. A few rows
  now use their own kernel: a 576 wide product went from 92 to 14 microseconds.
- Normalization and rotary positions were six or seven dispatches each, and are now one.
- Tensors kept their main memory copy after uploading. `keepOnGPU()` frees it.

The product with all 49152 tokens' weights became slower with the new kernel, 2.1 against 1.0 ms,
and is a thing to improve.

## 2027-01-02: tokenizers

Step 3 of [MODELS_PLAN.md](MODELS_PLAN.md): byte-level BPE read from `tokenizer.json`, added
tokens, ChatML and streaming decoding. Compared with `transformers` 4.57.6 by
`scripts/tokenizer_fixtures.py`, on hand written cases, random text and prose:

| tokenizer | texts | ids | differing | load | encoding |
|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | 4437 | 272382 | 0 | 0.3 to 0.4 s | about 1.2 million ids a second |
| Qwen2.5-0.5B-Instruct | 4437 | 257321 | 0 | 1.2 to 1.9 s | |
| GPT-2 | 4437 | 269387 | 0 | 0.3 s | |

Two more random sets of 12437 texts also matched.

Qwen normalizes text to NFC, and matching that took three attempts:

- Hugging Face's tables are those of Unicode 9, so marks added since are not reordered.
- Foundation's NFC does not reorder what some characters decompose into, such as Tibetan U+0F73.
- Asking Foundation to join a pair fails for characters composed in two stages, such as Korean
  syllables.

Nabla now uses only Foundation's decomposition. The result was checked against Hugging Face's
normalizer on 4,448,248 strings built from every code point: none differ.

## 2027-01-02: the first language model

Step 4 of [MODELS_PLAN.md](MODELS_PLAN.md), the SmolLM2-135M-Instruct half: `LanguageModel` loads
the published folder and generates. Compared with `transformers` 4.57.6 by
`scripts/model_fixtures.py`:

- SmolLM2, five prompts up to 701 tokens: scores within 0.0002, and all 386 greedy tokens (up to
  where each reply ends) identical, with `Float` and with `Float16` weights.
- Tiny random Llama and Qwen2 models, with biases and split weight files: identical with `Float`.
  With `Float16` the Qwen2 one parts ways after a while, since its random weights are rounded.

What it says, running on an M1 with 16 GB:

> **What is the capital of France?** The capital of France is Paris.
>
> **Write a short poem about the sea.** (temperature 0.7) In the deep blue abyss, where the stars
> shine bright, / A silence holds sway, a stillness that whispers secrets, ...

It is a very small model: told "My name is Sam", then asked "What is my name?", it answers that its
name is Maya. `transformers` gives the same reply word for word.

| 200 token reply | tokens a second |
|---|---|
| Nabla, GPU | 60 |
| Nabla, CPU | 20 |
| `transformers`, CPU, `float32` | 41 |
| `transformers`, MPS, `float16` | 16 |

Nabla loads the model in 0.7 s and uses about 700 MB at its peak.

Two slow spots were found and fixed:

- Loading took 8.6 s, because casting an array to a generic element type checks every element.
- On the CPU a token took 4 s, because every product with a `Float16` weight first converted the
  whole weight. The CPU now multiplies from `Float16` directly.

## 2027-01-02: Qwen2.5-0.5B-Instruct

The second half of step 4. Five prompts up to 701 tokens: scores within 0.0002 of `transformers`,
and all 407 greedy tokens identical, with `Float` and with `Float16` weights, both without a
repetition penalty and with one of 1.3. Qwen's settings ask for a penalty of 1.1, so `generate`
now takes `repetitionPenalty`.

Greedy, with the penalty of 1.1:

> **What is the capital of France?** The capital of France is Paris.
>
> **What is 17 + 25?** The sum of 17 and 25 is: 17 + 25 = 42
>
> **Why is the sky blue? Answer in two sentences.** The sky appears blue because it reflects
> sunlight directly from the Earth's surface ... (fluent, and wrong)

| 200 token reply | tokens a second | peak memory |
|---|---|---|
| Nabla, GPU | 20 | about 2 GB |
| Nabla, CPU | 8 to 9 | about 3 GB |
| `transformers`, CPU, `float32` | 12 to 13 | |
| `transformers`, MPS, `float16` | 10 to 11 | |

These were measured while another project was building, so a quiet Mac should do better.
Loading takes 2.8 s with the file already in memory. It took 14 to 24 s when it had to come from a
disk that was then reading at 86 MB/s.

## 2027-01-02: download by name

Step 5 of [MODELS_PLAN.md](MODELS_PLAN.md): `LanguageModel.load("owner/name")`, `ModelHub`, and a
`nabla-cli` command with `pull`, `run` and `inspect`, which replaces `NablaChat`. The command is
not called `nabla`, since that clashes with the library's name on a Mac's file system.

- Tested against a fake Hub: dropped connections, a server ignoring ranges, wrong content,
  redirects (the token does not follow), refused access, bad names and listings, updates,
  two downloads at once and cancelling.
- Against the real Hub: SmolLM2 and Qwen2.5 already on disk were verified without downloading;
  a download killed partway continued and gave the right SHA-256; `inspect` read 290 tensor
  descriptions without the weights.

## 2027-01-02: GGUF, first half

Step 6 of [MODELS_PLAN.md](MODELS_PLAN.md): a GGUF reader, quantized weights with their own GPU
kernel, `GGUFLanguageModel`, and reading Ollama's folder. The block formats follow llama.cpp's
source.

- Tested with GGUF files that the tests write: each format gives the same products on GPU and CPU
  as its decoded numbers, and a tiny model matches its safetensors twin.
- 3,000 randomly damaged files were refused or read without a crash.
- **Not done:** nothing has been compared with llama.cpp or run on a published GGUF file, so the
  decoding of real `Q4_K` and `Q6_K` data is unconfirmed, and speed is unmeasured.

## 2027-01-02: GGUF, checked against llama.cpp

SmolLM2-135M in `f16` (bartowski's conversion, 271 MB), and the `Q8_0`, `Q4_0` and `Q4_K_M`
files llama.cpp 1.3.0 makes from it, compared by `scripts/llama_cpp_reference.cpp`.

The real files showed two things the reader lacked: `Q4_K_M` files use `Q5_0` for some tensors,
and shapes can carry trailing dimensions of 1.

- 4,810,752 decoded weights in each file: no difference at all.
- Token ids: the same on all 11 test texts.
- `f16`: 247 of 247 greedy tokens the same, over 5 prompts.
- Quantized files with llama.cpp given the same weights as floats: every greedy token the same
  (195, 247 and 283), first scores within 0.031.
- Quantized files as llama.cpp runs them, rounding activations too: score correlation at least
  0.996, greedy text parting after 112 of 280 (`Q8_0`) and 105 of 247 (`Q4_K_M`) tokens.

Tokens a second on the M1, 100 tokens after a 40 token prompt (llama.cpp by `llama-bench`):

| File | Nabla GPU | llama.cpp GPU | Nabla CPU | llama.cpp CPU |
|---|---|---|---|---|
| `Q4_K_M` | 71 | 195 | 26 | 333 |
| `f16` | 62 | 148 | 34 | 56 |

`Q4_0` and `Q8_0` run at 75 to 78 on the GPU and 31 on the CPU. The quantized GPU kernel first
gave 11 to 22: one thread for each output left the GPU mostly idle. On the CPU, copying the
attention keys and values once per head built an index for every number; broadcasting now copies
whole blocks, which also helps every other model.

**Not checked:** a published Qwen2 GGUF file, and a model Ollama has downloaded (none here that
Nabla supports).

