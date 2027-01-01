# torch.nn coverage

Where each part of [PyTorch's `torch.nn`](https://docs.pytorch.org/docs/2.16/nn.html) is in
Nabla. Nabla puts channels last (`[batch, height, width, channels]`), and activations and
losses are mostly methods and functions, not classes.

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
| MultiheadAttention | planned (`SelfAttention` exists) |
| AdaptiveLogSoftmaxWithLoss | planned |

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

## Still planned

Containers, linear, sparse, dropout, convolution, pooling, padding, vision, shuffle,
normalization, recurrent, transformer and utility items. Existing so far: `Dense` (Linear),
`Embedding`, `Dropout`, `LayerNorm`, `Conv2D`, `maxPool2d`, `Sequential`, `TransformerBlock`.
