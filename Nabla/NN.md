# torch.nn coverage

Where each part of [PyTorch's `torch.nn`](https://docs.pytorch.org/docs/2.16/nn.html) is in
Nabla. Nabla puts channels last (`[batch, height, width, channels]`), and activations and
losses are mostly methods and functions, not classes.

## Checked against PyTorch

`scripts/torch_fixtures.py` records PyTorch's outputs and gradients, and
`Tests/NablaTests/TorchComparisonTests.swift` repeats them in Nabla with the same inputs and
weights. Its header shows how to run both. With PyTorch 2.16.0, all 864 tensors in 236 cases
agree to within 5e-6, on the CPU and on the GPU.

Not compared: anything random (dropout, `RReLU`, fractional max pooling, random pruning),
`orthogonalized` (a different method from PyTorch's), and the starting weights of new layers,
which Nabla draws differently.

## Activations

| PyTorch | Nabla |
|---|---|
| ReLU, ReLU6, Tanh, Sigmoid, SiLU, Mish, Softsign, Tanhshrink | `x.relu()`, `x.relu6()`, ... |
| ELU, SELU, CELU, GELU, LeakyReLU, Softplus, LogSigmoid | `x.elu(alpha:)`, `x.selu()`, `x.gelu(approximate:)`, ... |
| Hardtanh, Hardsigmoid, Hardswish, Hardshrink, Softshrink, Threshold | `x.hardTanh()`, ..., `x.thresholded(_:value:)` |
| GLU | `x.glu(axis:)` |
| Softmax, Softmin, LogSoftmax | `x.softmax(axis:)`, `x.softmin(axis:)`, `x.logSoftmax(axis:)` |
| Softmax2d | `x.softmax()` (channels are last) |
| Any of the above as a layer | `ActivationLayer(.gelu())`, or `activation:` on `Dense` and `Conv2D` |
| PReLU, RReLU | `PReLU(channels:)`, `RReLU(lower:upper:seed:)` |
| MultiheadAttention | `MultiheadAttention`, see below |
| AdaptiveLogSoftmaxWithLoss | `AdaptiveLogSoftmax`, see below |

## Losses and distances

All take `reduction: .mean` (default), `.sum` or `.none`.

| PyTorch | Nabla |
|---|---|
| L1Loss, MSELoss, HuberLoss, SmoothL1Loss | `l1Loss`, `mseLoss`, `huberLoss`, `smoothL1Loss` |
| CrossEntropyLoss, NLLLoss, LinearCrossEntropyLoss | `crossEntropyLoss`, `nllLoss`, `linearCrossEntropyLoss` (class labels only, not probability targets) |
| BCELoss, BCEWithLogitsLoss | `bceLoss`, `bceWithLogitsLoss` |
| PoissonNLLLoss, GaussianNLLLoss, KLDivLoss | `poissonNLLLoss`, `gaussianNLLLoss`, `klDivLoss` |
| MarginRankingLoss, HingeEmbeddingLoss, CosineEmbeddingLoss | `marginRankingLoss`, `hingeEmbeddingLoss`, `cosineEmbeddingLoss` |
| SoftMarginLoss, MultiLabelSoftMarginLoss, MultiLabelMarginLoss, MultiMarginLoss | `softMarginLoss`, `multiLabelSoftMarginLoss`, `multiLabelMarginLoss`, `multiMarginLoss` |
| TripletMarginLoss, TripletMarginWithDistanceLoss | `tripletMarginLoss`, `tripletMarginWithDistanceLoss` |
| CTCLoss | `ctcLoss` (`[batch, time, classes]`, runs on the CPU) |
| CosineSimilarity, PairwiseDistance | `cosineSimilarity`, `pairwiseDistance` |

## Dropout, linear, sparse and containers

| PyTorch | Nabla |
|---|---|
| Dropout | `Dropout(rate:seed:)` |
| Dropout1d, Dropout2d, Dropout3d | `ChannelDropout(rate:seed:)` |
| AlphaDropout, FeatureAlphaDropout | `AlphaDropout(rate:wholeChannels:seed:)` |
| Identity, Linear, Bilinear | `Identity()`, `Dense(inputs:outputs:activation:)` (always has a bias), `Bilinear` |
| Embedding, EmbeddingBag | `Embedding`, `EmbeddingBag(vocabulary:dimensions:pooling:)` (rows of equal length) |
| Flatten, Unflatten | `Flatten()`, `Unflatten(axis:into:)`, or `x.flattened()`, `x.unflattened(axis:into:)` |
| Module | any `@Model` struct |
| Sequential | `Sequential(a, b)` for two layers of different types; `LayerStack([...])` for many of one type |
| ModuleList, ParameterList | a Swift array of layers or of `Tensor<Float>` |
| ModuleDict, ParameterDict | not provided; use a `@Model` struct with named properties |
| LazyLinear and other lazy modules | not provided; Nabla layers take their sizes when created |
| Module hooks | not provided |

## Convolution, pooling, padding and vision

Everything is channels-last: `[batch, spatial..., channels]`.

| PyTorch | Nabla |
|---|---|
| Conv1d, Conv2d, Conv3d | `Conv1D`, `Conv2D`, `Conv3D` (`padding` is a number; no "same" or other padding modes: pad first) |
| ConvTranspose1d, 2d, 3d | `ConvTranspose`, with one window size per spatial axis |
| Unfold, Fold | `x.windows(size:...)`, `x.combiningWindows(output:size:...)`; results keep separate window axes |
| MaxPool1d, 2d, 3d | `x.maxPool(size:stride:padding:dilation:)` |
| MaxUnpool1d, 2d, 3d | `x.maxPoolIndices(size:stride:)` then `y.maxUnpool(indices, output:)` |
| AvgPool1d, 2d, 3d | `x.avgPool(size:stride:padding:countPadding:)` |
| LPPool1d, 2d, 3d | `x.lpPool(p:size:stride:)` |
| AdaptiveAvgPool, AdaptiveMaxPool 1d to 3d | `x.adaptiveAvgPool(output:)`, `x.adaptiveMaxPool(output:)` |
| FractionalMaxPool2d, 3d | `x.fractionalMaxPool(size:output:seed:)`; window positions differ from PyTorch's |
| ReflectionPad, ReplicationPad, ZeroPad, ConstantPad, CircularPad 1d to 3d | `x.padded(_:mode:)` or `Padding`; pairs are listed first axis first (PyTorch lists the last first) |
| Upsample, UpsamplingNearest2d, UpsamplingBilinear2d | `x.upsampled(to:mode:)` or `Upsample(scale:mode:)`; no bicubic or area modes |
| PixelShuffle, PixelUnshuffle | `x.pixelShuffled(_:)`, `x.pixelUnshuffled(_:)` |
| ChannelShuffle | `x.channelShuffled(groups:)` |

Pooling has no `ceil_mode`, and the pooling items are tensor methods, not layers.

## Normalization

| PyTorch | Nabla |
|---|---|
| BatchNorm1d, 2d, 3d | `BatchNorm(channels:momentum:epsilon:)`, always with scale, offset and recorded statistics |
| GroupNorm | `GroupNorm(groups:channels:)` |
| InstanceNorm1d, 2d, 3d | `InstanceNorm()` (PyTorch's defaults: nothing learned or recorded); `GroupNorm` with one group per channel for the learned form |
| LayerNorm | `LayerNorm(dimensions:)`, over the last axis only |
| RMSNorm | `RMSNorm(dimensions:)` |
| LocalResponseNorm | `LocalResponseNorm(size:)` or `x.localResponseNormalized(size:)` |
| SyncBatchNorm | not provided: Nabla runs on one device |
| Lazy forms | not provided |

`BatchNorm`'s recorded statistics are shared between copies of a model, and `saveWeights` and
`loadWeights` include them.

## Recurrent

Sequences are `[batch, time, inputs]`.

| PyTorch | Nabla |
|---|---|
| RNNCell, LSTMCell, GRUCell | `RNNCell`, `LSTMCell`, `GRUCell`: `cell(input, state)`; the LSTM state is hidden then memory in one tensor. `bias` and `hiddenBias` are PyTorch's `bias_ih` and `bias_hh` |
| RNN, LSTM, GRU | `RNN`, `LSTM`, `GRU` with layers, bidirectional and dropout; `layer(x)` returns the output, `layer.run(x, from:)` also the final state |
| RNNBase | `Recurrent<Cell>`, which also accepts your own `RecurrentCell` |

Not provided: LSTM projections (`proj_size`), packed sequences.

## Transformer and attention

| PyTorch | Nabla |
|---|---|
| MultiheadAttention | `MultiheadAttention`, with separate key and value sizes, an additive mask, key padding and dropout; `weights(_:_:)` returns the attention weights |
| TransformerEncoderLayer, TransformerDecoderLayer | same names; post-norm by default, `normalizeFirst:` for pre-norm |
| TransformerEncoder, TransformerDecoder | same names; `normalizesOutput:` adds the final norm |
| Transformer | `Transformer` |
| AdaptiveLogSoftmaxWithLoss | `AdaptiveLogSoftmax`: `loss(_:targets:)`, `logProbabilities`, `predict` |

Masks are additive (0 allows, -infinity forbids); `causalMask(n)` builds one. Padding marks
ignored tokens with 1. `SelfAttention` and `TransformerBlock` remain as the short forms.

## Utilities (`torch.nn.utils`)

| PyTorch | Nabla |
|---|---|
| clip_grad_norm_, clip_grads_with_norm_, get_total_norm | `gradient.clipNorm(to:p:)`, `gradient.totalNorm(p:)` |
| clip_grad_value_ | `gradient.clipValues(to:)` |
| parameters_to_vector, vector_to_parameters | `model.flattenedParameters()`, `model.setFlattenedParameters(_:)` |
| weight_norm | `v.weightNormalized(magnitude:)`, used where the weight is used |
| spectral_norm | `w.spectralNormalized(iterations:)`; it restarts the power iteration on every call |
| parametrizations.orthogonal | `w.orthogonalized()`, by Gram-Schmidt |
| parametrize, stateless.functional_call, skip_init | not needed: models are Swift values, so compute a weight in a property or copy the model and change it |
| prune | `Pruning.smallest`, `.global`, `.random`, `.structured` give masks to multiply by |
| fuse_conv_bn_eval, fuse_linear_bn_eval | `conv.fused(with: norm)` (2D), `dense.fused(with: norm)` |
| convert_conv*_weight_memory_format | not needed: Nabla has one layout |
| rnn.pad_sequence, rnn.unpad_sequence | `padSequences(_:value:)`, `unpadSequences(_:lengths:)` |
| rnn.PackedSequence and packing | not provided |
| Flatten, Unflatten | see above |

## Not provided at all

- Module hooks, including the global `register_module_*` ones.
- Lazy modules and their mixin: layers take their sizes when created.
- `DataParallel` and `DistributedDataParallel`: Nabla runs on one machine and one GPU.
