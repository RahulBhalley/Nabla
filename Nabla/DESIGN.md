# Nabla: design draft

`Nabla` is a working name. This is a deep learning library written from the ground up in Swift.
Status: see [PROGRESS.md](PROGRESS.md).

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

## API

The current API is documented in [API.md](API.md). The decisions behind it:

- No scalar type of our own: Swift already differentiates `Float` and `Double`.
- Value semantics and eager execution. Reshape, transpose and slice copy for now.
- Reverse mode only. Every derivative rule is checked against finite differences.
- `Mode` is passed to layers explicitly; there is no global training flag.
- Official Swift has no `KeyPathIterable`, so `@Model` generates the parameter traversal.
  It uses `swift-syntax`, the Swift project's package, at build time.

## Milestones

| # | Deliverable | Done when |
|---|---|---|
| 0 | Toolchain and spike | A custom type differentiates, and `@Model` works with the compiler's derivative code |
| 1 | CPU tensor and operations | All derivative rules pass finite-difference checks |
| 2 | Layers, losses, optimizers | XOR and MNIST train; a playground or command-line demo runs |
| 3 | Metal backend (done; `automatic` device choice is still cautious) | Same tests pass on GPU; speed measured against CPU |
| 4 | Data loading, saving weights, convolution, attention | A small transformer trains (done) |

## Risks and open questions

1. **Running programs.** The toolchain's binaries look for `libswift_Differentiation` in
   `/usr/lib/swift`, which macOS does not have. `scripts/swiftw` sets `DYLD_LIBRARY_PATH`.
   Apps will need the library bundled; that is not solved yet.
2. **Speed.** Our own kernels will be slower than MLX, possibly by a lot, until tuned.
3. **Accelerate.** Default here: do not use it, so CPU kernels are ours. It can be added later.
4. **Playgrounds** with a non-Xcode toolchain are untried, and risk 1 applies to them.
