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
| `t.multinomial(samples, replacement:using:)` | Draws positions along the last axis in proportion to the values (CPU) |
| `shape`, `rank`, `count`, `values`, `t[i, j]`, `item()` | Reading |

## Operations

All are differentiable except `argmax`, `multinomial` and `oneHot`. Binary operations broadcast like NumPy.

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

`Float` and `Float16` operations can run on the CPU or on the GPU through our own Metal shaders. On the GPU,
results stay there and operations are queued; reading `values`, `item()` or a subscript waits
for them.

| Setting | Meaning |
|---|---|
| `.automatic` (default) | GPU for very large operations and for data already there |
| `.cpu` | CPU only |
| `.gpu` | Every supported `Float` and `Float16` operation on the GPU; `Double` stays on the CPU |

**For training, use `.gpu`**: it was fastest at every model size measured.

```swift
Compute.$device.withValue(.gpu) {
  // build the model and train
}
```

`NABLA_DEVICE=cpu|gpu|automatic` sets the default for a run. `Compute.isGPUAvailable` says
whether there is a usable GPU, and `Compute.synchronize()` waits for queued work, for timing.
`multinomial`, `oneHot` and the binary cross entropy value run on the CPU.
`scripts/swiftw run NablaBench -c release` times operations and training steps.

## Float16

`Tensor<Float16>` supports the tensor operations and their derivatives. Convert with `cast`,
which is differentiable:

```swift
let half = x.cast(to: Float16.self)
let full = half.cast(to: Float.self)
```

Arithmetic inside an operation is done in `Float` and rounded once, so long sums do not stall
and `mean` works beyond 65,504 elements. A `sum` whose true value is above 65,504 is still
infinite. Layers, losses and optimizers use `Float` only, so `Float16` does not yet give mixed
precision training.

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
| `Adadelta(for:learningRate:rho:epsilon:weightDecay:)` | As `torch.optim.Adadelta` |

To lower the rate on a schedule, change `optimizer.learningRate` between epochs.

Create the optimizer for one model, then call `update(&model, with: gradient)`.

## Convolution and attention

Images are `[batch, height, width, channels]`; sequences are `[batch, tokens, dimensions]`.

| API | Meaning |
|---|---|
| `x.patches(height:width:stride:padding:)` | Every window: `[batch, rows, columns, height, width, channels]` |
| `x.maxPool2d(size:stride:)`, `x.maxPool(size:stride:padding:dilation:)` | Largest value per window and channel; stride defaults to size |
| `x.avgPool`, `x.lpPool`, `x.adaptiveAvgPool`, `x.adaptiveMaxPool`, `x.fractionalMaxPool` | Other pooling; see NN.md |
| `x.padded(_:mode:)`, `x.upsampled(to:mode:)`, `x.pixelShuffled(_:)` | Padding, resizing and shuffles |
| `Conv1D`, `Conv2D`, `Conv3D(inputs:outputs:size:stride:padding:dilation:groups:activation:using:)` | Convolution layers |
| `ConvTranspose(inputs:outputs:size:stride:padding:outputPadding:dilation:groups:using:)` | Transposed convolution over 1 to 3 spatial axes |
| `SelfAttention(dimensions:heads:causal:dropout:using:)` | Multi-head self-attention; `causal` hides later tokens; `dropout` drops attention weights in training |
| `TransformerBlock(dimensions:heads:causal:dropout:using:)` | Pre-norm attention and a ReLU network, each added to its input; `dropout` applies to both |

## Data

`LabeledDataset(inputs:labels:)` pairs one label with each row of inputs. `DataLoader` batches
any `Dataset` (`count` and `batch(_:)`), reshuffling each epoch from a seed.

```swift
var loader = DataLoader(train, batchSize: 128, shuffle: true, dropLast: false, seed: 42)
for (inputs, labels) in loader.epoch() { /* train */ }
```

## Saving and loading weights

```swift
try model.saveWeights(to: url)
try model.loadWeights(from: url)  // into a model built the same way
```

To continue training later, save the optimizer too. The file holds its settings, step count and
moments:

```swift
try optimizer.saveState(to: optimizerURL)
var restored = Adam(for: model)  // same kind of optimizer, same model structure
try restored.loadState(from: optimizerURL)
```

With both files, training continues exactly, provided the batches also repeat: a `DataLoader`
with the same seed repeats its order, so skip the epochs already done. The random state of
dropout layers is not saved.

The weight file holds parameter shapes and `Float` values in declaration order, not the model's
structure. A file that is damaged or does not match throws `WeightError` and leaves the model
unchanged.

### safetensors

The format Hugging Face tools use. Tensors are matched by name.

```swift
try model.saveSafeTensors(to: url)
try model.loadSafeTensors(from: url)   // a file, a .index.json, or a model folder
model.namedTensors                     // "layers.0.weight", "norm.running_mean", ...
```

Both take `renaming:` to map Nabla's names to the file's. Loading converts `F16`, `BF16` and
`F64` to `Float`, and changes nothing if a name or shape does not match; `allowingUnused: true`
ignores extra tensors in the file.

| API | Meaning |
|---|---|
| `SafeTensors(contentsOf:)` | Memory maps a file or a sharded model; `names`, `[name]`, `metadata` |
| `file[name]!.tensor()`, `.integers()`, `.booleans()` | One tensor, converted |
| `SafeTensor(tensor)`, `SafeTensors.write(_:to:metadata:)` | Writes any set of tensors |
| `SafeTensors.write(_:toDirectory:shardBytes:)` | Sharded files and their index |

Layouts are Nabla's own: `Dense` weights are `[inputs, outputs]` and convolutions are channels
last. A PyTorch checkpoint therefore does not load into Nabla layers yet.


## TensorBoard

`SummaryWriter` writes TensorBoard's event files directly, with nothing else to install in Swift.

```swift
let board = try SummaryWriter(logDirectory: URL(filePath: "runs/mnist"))
try board.addScalar("loss/train", loss, step: step)
try board.addHistogram("fc1/weight", model.fc1.weight, step: epoch)
try board.addImage("sample", image, step: epoch)  // [height, width, 1 or 3], values 0...1
```

View it with `tensorboard --logdir runs`, which comes from Python (`pip install tensorboard`).
The example programs log there when `NABLA_LOGDIR` is set:

```sh
NABLA_LOGDIR=runs scripts/swiftw run NablaTorchMNIST -c release
```

Each shows a `tqdm` style progress bar on standard error while it trains.

## Examples

Run each with `scripts/swiftw run <name> -c release`. MNIST programs need `scripts/fetch-mnist` once.

| Program | What it trains |
|---|---|
| `NablaDemo`, `NablaMNIST`, `NablaCNN` | Small first models, the last two on MNIST |
| `NablaText` | A small character transformer on this repository's `docs` |
| `NablaTorchMNIST` | `pytorch/examples/mnist` |
| `NablaVAE` | `pytorch/examples/vae` |
| `NablaDCGAN` | `pytorch/examples/dcgan` on MNIST |
| `NablaMNISTRNN` | `pytorch/examples/mnist_rnn` |
| `NablaSiamese` | `pytorch/examples/siamese_network` |
| `NablaForwardForward` | `pytorch/examples/mnist_forward_forward` |
| `NablaRegression` | `pytorch/examples/regression` |
| `NablaReinforce` | `pytorch/examples/reinforcement_learning` |
| `NablaSineWaves` | `pytorch/examples/time_sequence_prediction` |
| `NablaWordLM` | `pytorch/examples/word_language_model` |
| `NablaTranslation` | `pytorch/examples/language_translation` |
| `NablaSuperResolution` | `pytorch/examples/super_resolution` |
| `NablaGCN`, `NablaGAT` | `pytorch/examples/gcn` and `gat` on Cora |

The training programs run on the GPU unless `NABLA_DEVICE` says otherwise, and log to TensorBoard
when `NABLA_LOGDIR` is set. Some need data, looked for in `~/Library/Caches/Nabla`.

## Keeping the GPU busy

Reading a tensor's values (`item()`, `values`) waits for the GPU. In a training loop, take the loss
as a tensor and read it later or seldom:

```swift
let (loss, gradient) = lossAndGradient(at: model) { nllLoss($0(images), labels: labels) }
```

`values.segmentSum(segments, count: n)` adds rows into `n` groups and is differentiable.
`values.segmentMax(segments, count: n)` takes each group's largest values.

## Recurrent and transformer layers

```swift
var generator = SeededGenerator(seed: 1)
let lstm = LSTM(inputs: 32, hidden: 64, layers: 2, using: &generator)
let output = lstm(x)  // [batch, time, 64]

let encoder = TransformerEncoderLayer(dimensions: 64, heads: 4, using: &generator)
let encoded = encoder(output, mask: causalMask(output.shape[1]))
```

[NN.md](NN.md) lists the rest.

## Normalization

`BatchNorm`, `GroupNorm`, `InstanceNorm`, `LayerNorm`, `RMSNorm` and `LocalResponseNorm` take
`[batch, spatial..., channels]`. Call `BatchNorm` with `mode: .training` while training.

## Utilities

Gradient clipping (`gradient.clipNorm(to:)`), parameters as one vector, weight and spectral
normalization, pruning masks, batch norm fusing and sequence padding.

## Activations, losses and distances

[NN.md](NN.md) lists them all beside their PyTorch names.

## A compiler bug to know about

Swift 6.4.4 can miscompile gradient rules in optimized builds, giving wrong gradients without
any warning. Nabla turns off the compiler pass involved for its own release builds (see
`Package.swift`). If you write differentiable functions in your own target, check their
gradients in a release build, for example against finite differences.

## Language model blocks

The parts of Llama and Qwen style models, for running them. Weights may be `Float16`, which
halves their memory; the values passing through stay `Float`.

```swift
var cache = KeyValueCache()
let hidden = block(prompt, cache: &cache)           // [batch, tokens, dimensions]
let next = block(oneMoreToken, cache: &cache)       // only the new token is computed
let token = Sampler(temperature: 0.8, topK: 50, topP: 0.95)(logits, using: &generator)
```

| API | Meaning |
|---|---|
| `x.times(weight)` | `[..., in]` times a fixed `[in, out]` weight in `Float` or `Float16` |
| `x.rotated(offset:base:)` | Rotary positions, as Hugging Face's Llama applies them |
| `scaledDotProductAttention(q, k, v, causal:)` | One GPU kernel; `q` may have several heads per key head |
| `KeyValueCache` | Keys and values of the tokens seen so far |
| `GroupedQueryAttention`, `GatedFeedForward`, `DecoderBlock` | The layers, built from their weights |
| `Sampler(temperature:topK:topP:)`, `.greedy` | Chooses tokens as Hugging Face does |
| `tensor.keepOnGPU()` | Holds large weights once, on the GPU |

Gradients reach the inputs of these blocks, not their weights.

## Tokenizers

Byte-level BPE from a model's `tokenizer.json`, checked against Hugging Face for SmolLM2, Qwen2.5
and GPT-2.

```swift
let tokenizer = try Tokenizer(directory: folder)   // tokenizer.json and tokenizer_config.json
let prompt = try tokenizer.chatText([.user("Why is the sky blue?")])
let ids = tokenizer.encode(prompt)
var reply = StreamingDecoder(tokenizer)
print(reply.add(next), terminator: "")             // whole characters only
```

| API | Meaning |
|---|---|
| `encode(_:)`, `decode(_:skipSpecialTokens:)` | Text to ids and back |
| `chatText(_:addGenerationPrompt:)` | A ChatML conversation, with the model's default system message |
| `endOfText`, `startOfText`, `id(of:)`, `count` | Special tokens and size |
| `StreamingDecoder` | Decodes one id at a time |

A file that asks for anything else, such as a SentencePiece model, another normalizer or a
start-of-text template, is refused. Tool calls in chat templates are not covered.

## Language models

A Llama or Qwen2 style model, loaded from a folder laid out as on Hugging Face (`config.json`,
safetensors weights, tokenizer files).

```swift
let model = try LanguageModel(directory: folder)            // Float16 weights
let answer = try model.generate("Why is the sky blue?") { print($0, terminator: "") }
```

| API | Meaning |
|---|---|
| `generate(_:)`, `reply(to:)` | Answer a question, or a conversation of `ChatMessage`s |
| `complete(_:)` | Continue a text without the chat form |
| `generate(tokens:)` | Ids in, ids out; `onToken` can stop it |
| `logits(_:caches:)`, `newCaches()` | The scores of the next token |
| `maxTokens`, `sampler`, `seed` | Length, and how each token is chosen (greedy unless told) |
| `repetitionPenalty` | Above 1, discourages tokens already in the text, as Hugging Face does |
| `CausalLanguageModel<Float>` | The same with `Float` weights, twice the memory |

A setting in `config.json` that would change the result and is not reproduced (another model type,
rotary scaling, a sliding window) is refused. The model can only be run, not yet trained.

### Download by name

```swift
let model = try await LanguageModel.load("Qwen/Qwen2.5-0.5B-Instruct")
```

The files that are read (never pickled weights) go into `~/Library/Caches/Nabla/hub/owner/name`.
Each is checked against the size and hash the Hub lists, an interrupted download continues where
it stopped, and a complete model needs no network. `HF_TOKEN` is needed only for gated or private
models, is sent only to the Hub and is not stored.

| API | Meaning |
|---|---|
| `LanguageModel.load(_:revision:hub:progress:)` | Download if needed, then load |
| `ModelHub().download(_:revision:update:progress:)` | The model's folder; `update` asks whether it changed |
| `list(_:)`, `contents(of:in:)`, `tensors(of:in:)` | Look without downloading the weights |
| `cached(_:)`, `folder(for:)` | What is here, and where |

```bash
scripts/swiftw run -c release nabla-cli inspect Qwen/Qwen2.5-0.5B-Instruct
scripts/swiftw run -c release nabla-cli pull Qwen/Qwen2.5-0.5B-Instruct
scripts/swiftw run -c release nabla-cli run Qwen/Qwen2.5-0.5B-Instruct --repetition-penalty 1.1
```

## GGUF and quantized models

The single-file format of llama.cpp and Ollama, for Llama and Qwen2 style models. Weights stay
as stored and are decoded as they are multiplied: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`,
`Q4_K` and `Q6_K` (so `Q4_K_M` files), on the GPU or the CPU.

Decoded weights equal llama.cpp's exactly. Nabla keeps activations in floats, so on quantized
files its scores differ a little from llama.cpp, which rounds them to 8 bits. It is also slower
than llama.cpp: see [PROGRESS.md](PROGRESS.md).

```swift
let model = try GGUFLanguageModel(contentsOf: file)
let model = try GGUFLanguageModel(contentsOf: Ollama.modelFile("smollm2:135m"))   // read only
let answer = try model.generate("Why is the sky blue?")
```

| API | Meaning |
|---|---|
| `GGUFFile(contentsOf:)` | Settings and tensors of any GGUF file, version 2 or 3 |
| `GGUFLanguageModel` | Generates like `LanguageModel` (both are `TextGenerator`s) |
| `QuantizedWeight` | One quantized matrix: `rows(_:)` decodes, `multiply(_:)` uses it |
| `Ollama.modelFile(_:)` | The file of a model Ollama has downloaded |
| `Tokenizer(gguf:)` | The byte-level tokenizer inside the file |

`nabla-cli run` and `inspect` also take a `.gguf` file or `ollama:<name>`.

## Not there yet

`Float16` training layers and mixed precision training, saving dropout and data loader positions. [NN.md](NN.md) lists the parts of `torch.nn` that are not provided.
