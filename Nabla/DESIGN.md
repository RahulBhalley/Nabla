# Nabla: design draft

`Nabla` is a working name. This is a deep learning library written from the ground up in Swift.
Status: milestones 0 and 1 are done (`scripts/swiftw test`, 2027-01-01). Sketches for layers,
optimizers and data are still targets.

## Rules

- From Swift we use the language, the standard library and `_Differentiation`.
- Tensors, kernels, derivatives, layers, losses, optimizers and data loading are ours.
- MLX Swift, PyTorch and `tensorflow/swift-apis` are references only, never dependencies.
- Target: official Swift 6.4.4 toolchain, Xcode 27, Apple silicon.

## Layers of the library

```mermaid
flowchart TD
  Train[Training: losses, optimizers, data loading] --> Layers[Layers and models]
  Layers --> Ops[Tensor ops + derivative rules]
  Ops --> Tensor[Tensor: shape, strides, storage]
  Tensor --> Backend{Backend}
  Backend --> CPU[CPU kernels in Swift]
  Backend --> Metal[Our own Metal shaders]
  Swift[Swift _Differentiation] -.-> Ops
  Swift -.-> Layers
```

## Scalars

Swift already differentiates `Float` and `Double`, so there is no scalar type of our own.
We define which types a tensor may hold:

```swift
public protocol TensorElement: BitwiseCopyable, Sendable, Equatable {}   // Float, Float16, Int32, Bool
public protocol FloatingElement: TensorElement, BinaryFloatingPoint, Differentiable {}
```

## Tensor

```swift
public struct Tensor<Element: TensorElement>: Sendable, Equatable {
    public private(set) var shape: [Int]
    public internal(set) var values: [Element]   // contiguous, row-major, copy on write
}

extension Tensor: Differentiable where Element: FloatingElement {
    public typealias TangentVector = Tensor
    public mutating func move(by offset: Tensor) { /* adds, keeps self.shape */ }
}
```

- Value semantics, eager execution, NumPy broadcasting rules.
- Reshape, transpose and slice copy. Shared-storage views can come later if speed needs them.
- Elements are `Float`, `Double` (used by gradient checks), `Int32` and `Bool`. `Float16` comes
  with the Metal backend. Arithmetic is defined for floating elements only.
- `@Model` and the optimizers cover `Float` parameters only.
- Shape mistakes stop the program with a message naming both shapes.
- `AdditiveArithmetic.zero` cannot know a shape, so it is a rank-0 zero that broadcasts.
  Derivative rules therefore reduce each gradient back to its input's shape.

## Operations

| Group | First version |
|---|---|
| Create | `zeros`, `ones`, `full`, `arange`, `randomUniform`, `randomNormal` (own seeded generator) |
| Shape | `reshaped`, `transposed`, `expanded`, `concatenated`, `slice`, element subscript (row selection for `Embedding` comes in milestone 2) |
| Elementwise | `+ - * /`, `exp`, `log`, `sqrt`, `pow`, `tanh`, `relu`, `sigmoid` |
| Reduce | `sum`, `mean`, `max`, `argmax` |
| Linear algebra | `matmul` |
| Neural | `softmax`, `logSoftmax` (later: `conv2d`, pooling) |

Each differentiable primitive is a forward kernel plus one derivative rule:

```swift
@derivative(of: matmul)
func vjpMatmul<E: FloatingElement>(_ a: Tensor<E>, _ b: Tensor<E>)
    -> (value: Tensor<E>, pullback: (Tensor<E>) -> (Tensor<E>, Tensor<E>)) {
    (matmul(a, b), { v in (matmul(v, b.transposed()), matmul(a.transposed(), v)) })
}
```

Only reverse mode is in scope. Every rule is checked against finite differences.

## Layers and models

```swift
public protocol Layer: Differentiable {
    associatedtype Input: Differentiable
    associatedtype Output: Differentiable
    @differentiable(reverse)
    func callAsFunction(_ input: Input, mode: Mode) -> Output   // .training or .inference
}

@Model
struct MLP: Layer {
    var hidden: Dense = Dense(inputs: 784, outputs: 128, activation: relu)
    var output: Dense = Dense(inputs: 128, outputs: 10)
}
```

First layers: `Dense`, `Embedding`, `Dropout`, `LayerNorm`, `Sequential`.
Mode is passed explicitly; there is no global training flag.
`@Model` needs an explicit type on every differentiable `var`, because a macro cannot infer it.

## Updating parameters

Official Swift has no `KeyPathIterable`, so optimizers cannot discover weights by themselves.
Our `@Model` macro generates the `TangentVector`, `move(by:)` and this conformance:

```swift
public protocol ParameterVector: AdditiveArithmetic, Differentiable {
    mutating func combine(_ other: Self, _ body: (inout Tensor<Float>, Tensor<Float>) -> Void)
}
```

Arrays of layers need their own conformance. The macro uses `swift-syntax`, the Swift
project's package, at build time.

## Losses and optimizers

```swift
let (loss, gradient) = valueWithGradient(at: model) { model in
    softmaxCrossEntropy(logits: model(x, mode: .training), labels: y)
}
optimizer.update(&model, with: gradient)
```

- Losses: `meanSquaredError`, `softmaxCrossEntropy`, `binaryCrossEntropy`.
- Optimizers: `SGD` (momentum), `Adam`, `AdamW`. State is created from the first gradient's
  structure, because the zero of an array of layers is empty.

## Data

`Dataset` (count and subscript) and `DataLoader` (seeded shuffle, batching). Plain Swift.

## Milestones

| # | Deliverable | Done when |
|---|---|---|
| 0 | Toolchain and spike | A custom type differentiates, and `@Model` works with the compiler's derivative code |
| 1 | CPU tensor and operations | All derivative rules pass finite-difference checks |
| 2 | Layers, losses, optimizers | XOR and MNIST train; a playground or command-line demo runs |
| 3 | Metal backend | Same tests pass on GPU; speed measured against CPU |
| 4 | Data loading, saving weights, convolution, attention | A small transformer trains |

## Risks and open questions

1. **Running programs.** The toolchain's binaries look for `libswift_Differentiation` in
   `/usr/lib/swift`, which macOS does not have. `scripts/swiftw` sets `DYLD_LIBRARY_PATH`.
   Apps will need the library bundled; that is not solved yet.
2. **Speed.** Our own kernels will be slower than MLX, possibly by a lot, until tuned.
3. **Accelerate.** Default here: do not use it, so CPU kernels are ours. It can be added later.
4. **Playgrounds** with a non-Xcode toolchain are untried, and risk 1 applies to them.
