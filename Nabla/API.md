# Nabla API reference

What exists in `Sources/Nabla` today. Plans are in [DESIGN.md](DESIGN.md), results in
[PROGRESS.md](PROGRESS.md). `import Nabla` also imports `_Differentiation`.

## Running

Needs the swift.org Swift 6.4.4 toolchain, installed for your user. Xcode's compiler has no
`_Differentiation`. From the `Nabla` folder:

```bash
scripts/swiftw test
```

```bash
scripts/swiftw run NablaMNIST -c release
```

`scripts/fetch-mnist` downloads MNIST to `~/Library/Caches/Nabla/mnist`.

## Quick start

```swift
import Nabla

@Model
struct Classifier: Layer {
  var hidden: Dense
  var output: Dense

  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    output(hidden(input, mode: mode), mode: mode)
  }
}

var generator = SeededGenerator(seed: 42)
var model = Classifier(
  hidden: Dense(inputs: 784, outputs: 128, activation: .relu, using: &generator),
  output: Dense(inputs: 128, outputs: 10, using: &generator))
var optimizer = Adam(for: model, learningRate: 0.001)

let (loss, gradient) = valueWithGradient(at: model) {
  softmaxCrossEntropy(logits: $0(images, mode: .training), labels: labels)
}
optimizer.update(&model, with: gradient)
```

## Tensor

`Tensor<Element>` is a value type: a `shape` and contiguous row-major `values`.
Elements are `Float`, `Double`, `Int32` or `Bool`. Arithmetic and derivatives need `Float`
or `Double`; layers and optimizers use `Float`.

| API | Meaning |
|---|---|
| `Tensor(shape:values:)`, `Tensor(scalar)`, `Tensor(shape:repeating:)` | Build a tensor |
| `.zeros`, `.ones`, `.full(shape, value)`, `.arange(n)` | Filled tensors |
| `.randomUniform(shape, low:high:using:)` | Uniform values, seeded |
| `.randomNormal(shape, mean:standardDeviation:using:)` | Normal values, seeded |
| `shape`, `rank`, `count`, `values`, `t[i, j]`, `item()` | Reading |

## Operations

All are differentiable except `argmax` and `oneHot`. Binary operations broadcast like NumPy.

| API | Meaning |
|---|---|
| `+ - * /`, unary `-` | Elementwise; `*` and `/` also take a scalar on the right |
| `exp()`, `log()`, `sqrt()`, `pow(p)` | Math |
| `relu()`, `tanh()`, `sigmoid()` | Activations |
| `softmax(axis:)`, `logSoftmax(axis:)` | Last axis by default |
| `matmul(a, b)` | Last two axes; leading axes are batches |
| `sum(axes:keepDimensions:)`, `mean(axes:keepDimensions:)` | All axes by default |
| `max(axis:)`, `argmax(axis:)` | Tied maxima share the gradient |
| `reshaped(to:)`, `transposed(_:)`, `expanded(to:)` | Shape |
| `slice(range, axis:)`, `concatenated(with:axis:)` | Cut and join |
| `rows(indices)` | Pick rows along axis 0, repeats allowed |
| `oneHot(labels, classes:)` | Labels to `[batch, classes]` |
| `normalizedLastAxis(epsilon:)` | Zero mean, unit variance |

Wrong shapes stop the program with a message.

## Devices

`Float` operations can run on the CPU or on the GPU through our own Metal shaders. On the GPU,
results stay there and operations are queued; reading `values`, `item()` or a subscript waits
for them.

| Setting | Meaning |
|---|---|
| `.automatic` (default) | GPU for very large operations and for data already there |
| `.cpu` | CPU only |
| `.gpu` | Every supported `Float` operation on the GPU; `Double` stays on the CPU |

**For training, use `.gpu`**: it was fastest at every model size measured.

```swift
Compute.$device.withValue(.gpu) {
  // build the model and train
}
```

`NABLA_DEVICE=cpu|gpu|automatic` sets the default for a run. `Compute.isGPUAvailable` says
whether there is a usable GPU, and `Compute.synchronize()` waits for queued work, for timing.
Slicing, joining, `rows`, `argmax` and the binary cross entropy value run on the CPU.
`scripts/swiftw run NablaBench -c release` times operations and training steps.

## Models

`@Model` on a struct generates its gradient type (`TangentVector`), `move(by:)` and
`parameterValues`.

- Every trainable `var` needs a written type: `var hidden: Dense`.
- Mark settings and counters `@noDerivative`. `let` properties are skipped.
- Fields can be `Tensor<Float>`, other models, or arrays of models.

`Layer` requires `callAsFunction(_ input:, mode:)`, where `Mode` is `.training` or
`.inference`. A default of `.inference` on your own layer lets you write `model(x)`.

## Layers

| Layer | Notes |
|---|---|
| `Dense(inputs:outputs:activation:using:)` | `activation(x * weight + bias)`; Glorot initial weights |
| `Embedding(vocabulary:dimensions:using:)` | Takes `Tensor<Int32>` ids; not a `Layer` |
| `Dropout(rate:seed:)` | Active only in `.training` |
| `LayerNorm(dimensions:epsilon:)` | Over the last axis |
| `Sequential(first, second)` | Nest for longer chains |

`Activation` is `.identity`, `.relu`, `.tanh` or `.sigmoid`.

## Losses

| Function | Input |
|---|---|
| `meanSquaredError(prediction, target)` | Same shapes |
| `softmaxCrossEntropy(logits:labels:)` | `[batch, classes]` and `Int32` labels |
| `binaryCrossEntropy(logits:targets:)` | Same shapes, targets in 0...1 |

Each returns the mean as a single number.

## Optimizers

| Optimizer | Notes |
|---|---|
| `SGD(for:learningRate:momentum:)` | Momentum is off by default |
| `Adam(for:learningRate:beta1:beta2:epsilon:weightDecay:)` | `weightDecay > 0` gives AdamW; it decays biases too |

Create the optimizer for one model, then call `update(&model, with: gradient)`.

## Not there yet

GPU kernels for slicing, joining and row selection, convolution, attention, `Float16`, data loader, saving and loading weights.
