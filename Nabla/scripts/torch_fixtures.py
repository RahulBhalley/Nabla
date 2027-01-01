#!/usr/bin/env python3
"""Writes PyTorch's outputs and gradients for Tests/NablaTests/TorchComparisonTests.swift.

    python3 -m venv /tmp/torch && /tmp/torch/bin/pip install torch
    /tmp/torch/bin/python scripts/torch_fixtures.py /tmp/torch/fixtures.json
    NABLA_TORCH_FIXTURES=/tmp/torch/fixtures.json scripts/swiftw test --filter TorchComparison

Everything is written in Nabla's layouts: channels last, weights as [inputs, outputs].
Gradients are of sum(output * w) for a random w that is stored with the case.
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils as utils

torch.manual_seed(0)
torch.set_num_threads(2)
CASES = {}


def case(name, inputs, outputs):
    def pack(t):
        t = t.detach()
        return {"shape": list(t.shape), "data": t.reshape(-1).double().tolist()}

    assert name not in CASES, name
    CASES[name] = {"in": {k: pack(v) for k, v in inputs.items()},
                   "out": {k: pack(v) for k, v in outputs.items()}}


def rand(*shape, low=-1.0, high=1.0):
    return torch.rand(shape) * (high - low) + low


def leaf(t):
    return t.detach().clone().requires_grad_(True)


def cl(t):  # [batch, channels, ...] to [batch, ..., channels]
    return t.permute(0, *range(2, t.dim()), 1)


def cf(t):  # the reverse
    return t.permute(0, t.dim() - 1, *range(1, t.dim() - 1))


def unary(name, f, x):
    """A function of one channels-last tensor."""
    x = leaf(x)
    y = f(x)
    w = rand(*y.shape)
    (y * w).sum().backward()
    case(name, {"x": x, "w": w}, {"y": y, "gx": x.grad})


# Activations
x = torch.cat([rand(40, low=-8, high=8), torch.tensor([-30.0, -2.0, -0.3, 0.2, 2.0, 7.0, 30.0, 0.49])]).reshape(6, 8)
for name, f in {
    "relu": F.relu, "relu6": F.relu6, "tanh": torch.tanh, "sigmoid": torch.sigmoid, "silu": F.silu,
    "mish": F.mish, "softsign": F.softsign, "tanhshrink": F.tanhshrink, "elu": lambda v: F.elu(v, 0.7),
    "selu": F.selu, "celu": lambda v: F.celu(v, 0.6), "gelu": F.gelu,
    "gelu_tanh": lambda v: F.gelu(v, approximate="tanh"), "leaky_relu": lambda v: F.leaky_relu(v, 0.1),
    "softplus": F.softplus, "softplus_beta": lambda v: F.softplus(v, 2.5, 3.0), "logsigmoid": F.logsigmoid,
    "hardtanh": lambda v: F.hardtanh(v, -0.5, 1.5), "hardsigmoid": F.hardsigmoid, "hardswish": F.hardswish,
    "hardshrink": lambda v: F.hardshrink(v, 0.4), "softshrink": lambda v: F.softshrink(v, 0.4),
    "threshold": lambda v: F.threshold(v, 0.1, -2.0), "glu": F.glu, "softmax": lambda v: F.softmax(v, -1),
    "softmin": lambda v: F.softmin(v, -1), "logsoftmax": lambda v: F.log_softmax(v, -1),
    "erf": torch.erf, "abs": torch.abs,
}.items():
    unary("act." + name, f, x)

prelu = nn.PReLU(3, 0.3)
with torch.no_grad():
    prelu.weight.copy_(torch.tensor([0.1, 0.25, -0.4]))
px = leaf(rand(4, 5, 3))
y = cl(prelu(cf(px)))
w = rand(*y.shape)
(y * w).sum().backward()
case("act.prelu", {"x": px, "w": w, "slope": prelu.weight}, {"y": y, "gx": px.grad, "gslope": prelu.weight.grad})


# Losses
def loss(name, f, inputs, extras=None, reductions=("mean", "sum", "none")):
    """`inputs` are differentiated; `extras` are not."""
    extras = extras or {}
    for reduction in reductions:
        leaves = {k: leaf(v) for k, v in inputs.items()}
        y = f(reduction=reduction, **leaves, **extras)
        w = rand(*y.shape)
        (y * w).sum().backward()
        out = {"y": y}
        out.update({"g" + k: v.grad for k, v in leaves.items()})
        case(f"loss.{name}.{reduction}", {**inputs, **extras, "w": w}, out)


a, b = rand(4, 5, low=-3, high=3), rand(4, 5, low=-3, high=3)
labels = torch.tensor([0, 3, -100, 4])
classes = torch.tensor([0, 3, 2, 4])
weight = torch.tensor([0.5, 1.0, 2.0, 0.25, 3.0])
signs = (torch.rand(4, 5) > 0.5).float() * 2 - 1
signs1 = (torch.rand(4) > 0.5).float() * 2 - 1
binary = (torch.rand(4, 5) > 0.5).float()
loss("l1", lambda input, target, reduction: F.l1_loss(input, target, reduction=reduction), {"input": a, "target": b})
loss("mse", lambda input, target, reduction: F.mse_loss(input, target, reduction=reduction), {"input": a, "target": b})
loss("huber", lambda input, target, reduction: F.huber_loss(input, target, delta=0.7, reduction=reduction), {"input": a, "target": b})
loss("smooth_l1", lambda input, target, reduction: F.smooth_l1_loss(input, target, beta=0.7, reduction=reduction), {"input": a, "target": b})
loss("nll", lambda input, labels, weight, reduction: F.nll_loss(input, labels, weight=weight, reduction=reduction),
     {"input": F.log_softmax(a, -1)}, {"labels": labels, "weight": weight})
loss("cross_entropy", lambda input, labels, reduction: F.cross_entropy(input, labels, reduction=reduction),
     {"input": a}, {"labels": classes})
loss("cross_entropy_all", lambda input, labels, weight, reduction: F.cross_entropy(
    input, labels, weight=weight, label_smoothing=0.15, reduction=reduction),
    {"input": a}, {"labels": labels, "weight": weight})
for reduction in ("mean", "sum", "none"):
    m = nn.LinearCrossEntropyLoss(5, 4, reduction=reduction)
    x = leaf(a)
    y = m(x, torch.tensor([0, 3, 2, 1]))
    w = rand(*y.shape)
    (y * w).sum().backward()
    case("loss.linear_cross_entropy." + reduction,
         {"input": x, "weight": m.linear.weight.t(), "labels": torch.tensor([0, 3, 2, 1]), "w": w},
         {"y": y, "ginput": x.grad, "gweight": m.linear.weight.grad.t()})
loss("bce", lambda input, target, weight, reduction: F.binary_cross_entropy(input, target, weight=weight, reduction=reduction),
     {"input": torch.sigmoid(a)}, {"target": binary, "weight": weight})
loss("bce_logits", lambda input, target, weight, positive, reduction: F.binary_cross_entropy_with_logits(
    input, target, weight=weight, pos_weight=positive, reduction=reduction),
    {"input": a}, {"target": binary, "weight": weight, "positive": weight.flip(0)})
counts = torch.tensor([[0.0, 1, 2, 5, 3]]).repeat(4, 1)
loss("poisson", lambda input, target, reduction: F.poisson_nll_loss(input, target, log_input=True, full=True, reduction=reduction),
     {"input": a}, {"target": counts})
loss("poisson_linear", lambda input, target, reduction: F.poisson_nll_loss(input, target, log_input=False, reduction=reduction),
     {"input": torch.sigmoid(a)}, {"target": counts})
loss("gaussian", lambda input, target, variance, reduction: F.gaussian_nll_loss(input, target, variance, full=True, reduction=reduction),
     {"input": a, "variance": torch.sigmoid(b)}, {"target": b})
loss("kl", lambda input, target, reduction: F.kl_div(input, target, reduction=reduction),
     {"input": F.log_softmax(a, -1)}, {"target": F.softmax(b, -1)})
loss("kl_log", lambda input, target, reduction: F.kl_div(input, target, log_target=True, reduction=reduction),
     {"input": F.log_softmax(a, -1)}, {"target": F.log_softmax(b, -1)})
loss("kl_batchmean", lambda input, target, reduction: F.kl_div(input, target, reduction="batchmean"),
     {"input": F.log_softmax(a, -1)}, {"target": F.softmax(b, -1)}, reductions=("mean",))
loss("margin_ranking", lambda first, second, target, reduction: F.margin_ranking_loss(first, second, target, margin=0.3, reduction=reduction),
     {"first": a, "second": b}, {"target": signs})
loss("hinge", lambda input, target, reduction: F.hinge_embedding_loss(input, target, margin=0.8, reduction=reduction),
     {"input": a}, {"target": signs})
loss("soft_margin", lambda input, target, reduction: F.soft_margin_loss(input, target, reduction=reduction),
     {"input": a}, {"target": signs})
loss("multilabel_soft", lambda input, target, weight, reduction: F.multilabel_soft_margin_loss(input, target, weight=weight, reduction=reduction),
     {"input": a}, {"target": binary, "weight": weight})
multi = torch.tensor([[3, 0, -1, -1, -1], [1, -1, 2, -1, -1], [4, 2, 0, -1, -1], [0, -1, -1, -1, -1]])
loss("multilabel_margin", lambda input, labels, reduction: F.multilabel_margin_loss(input, labels, reduction=reduction),
     {"input": a}, {"labels": multi})
loss("multi_margin", lambda input, labels, reduction: F.multi_margin_loss(input, labels, reduction=reduction),
     {"input": a}, {"labels": classes})
loss("multi_margin_all", lambda input, labels, weight, reduction: F.multi_margin_loss(
    input, labels, p=2, margin=0.6, weight=weight, reduction=reduction),
    {"input": a}, {"labels": classes, "weight": weight})
loss("cosine_embedding", lambda first, second, target, reduction: F.cosine_embedding_loss(first, second, target, margin=0.2, reduction=reduction),
     {"first": a, "second": b}, {"target": signs1})
p, n = rand(4, 5), rand(4, 5)
loss("triplet", lambda anchor, positive, negative, reduction: F.triplet_margin_loss(anchor, positive, negative, reduction=reduction),
     {"anchor": a, "positive": p, "negative": n})
loss("triplet_swap", lambda anchor, positive, negative, reduction: F.triplet_margin_loss(
    anchor, positive, negative, margin=2.0, p=3, swap=True, reduction=reduction),
    {"anchor": a, "positive": p, "negative": n})
loss("triplet_distance", lambda anchor, positive, negative, reduction: F.triplet_margin_with_distance_loss(
    anchor, positive, negative, distance_function=lambda u, v: 1 - F.cosine_similarity(u, v), swap=True, reduction=reduction),
    {"anchor": a, "positive": p, "negative": n})
loss("cosine_similarity", lambda first, second, reduction: F.cosine_similarity(first, second),
     {"first": a, "second": b}, reductions=("none",))
loss("pairwise", lambda first, second, reduction: F.pairwise_distance(first, second, p=3.0),
     {"first": a, "second": b}, reductions=("none",))

# CTC: gradients are taken with respect to the logits.
targets = [[1, 2, 2], [3], [1, 4, 1, 2]]
padded = torch.tensor([t + [0] * (4 - len(t)) for t in targets])
for reduction in ("mean", "sum", "none"):
    logits = leaf(rand(3, 9, 5, low=-2, high=2))
    lengths = torch.tensor([9, 7, 8])
    y = F.ctc_loss(F.log_softmax(logits, -1).transpose(0, 1), padded, lengths,
                   torch.tensor([len(t) for t in targets]), reduction=reduction)
    w = rand(*y.shape)
    (y * w).sum().backward()
    case("loss.ctc." + reduction, {"input": logits, "w": w}, {"y": y, "ginput": logits.grad})


# Layers
def run(name, module, x, params, call=None, to_torch=cf, from_torch=cl, extra=None):
    """`params` maps a Nabla name to (torch parameter, torch-to-Nabla layout)."""
    x = leaf(x)
    y = from_torch(module(to_torch(x))) if call is None else call(x)
    w = rand(*y.shape)
    module.zero_grad()
    (y * w).sum().backward()
    inputs = {"x": x, "w": w}
    out = {"y": y, "gx": x.grad}
    for key, (param, layout) in params.items():
        inputs[key] = layout(param)
        out["g" + key] = layout(param.grad)
    inputs.update(extra or {})
    case(name, inputs, out)


same = lambda t: t
T = lambda t: t.t()
identity = dict(to_torch=same, from_torch=same)


def linear_params(prefix, m):
    out = {prefix + "weight": (m.weight, T)}
    if m.bias is not None:
        out[prefix + "bias"] = (m.bias, same)
    return out


m = nn.Linear(4, 3)
run("linear", m, rand(5, 4), linear_params("", m), **identity)
m = nn.Bilinear(3, 4, 2)
second = rand(5, 4)
run("bilinear", m, rand(5, 3), {"weight": (m.weight, lambda t: t.permute(1, 0, 2)), "bias": (m.bias, same)},
    call=lambda v: m(v, second), extra={"second": second})

conv_weight = lambda t: t.permute(*range(2, t.dim()), 1, 0).reshape(-1, t.shape[0])
for name, dims, kw in [
    ("conv1d", 1, dict(kernel_size=3, stride=2, padding=1)),
    ("conv1d_dilated", 1, dict(kernel_size=3, dilation=2, groups=2)),
    ("conv2d", 2, dict(kernel_size=3)),
    ("conv2d_all", 2, dict(kernel_size=3, stride=2, padding=1, dilation=2, groups=2)),
    ("conv3d", 3, dict(kernel_size=2, stride=2, padding=1)),
]:
    m = [nn.Conv1d, nn.Conv2d, nn.Conv3d][dims - 1](4, 6, **kw)
    run(name, m, rand(2, *[7, 6, 5][:dims], 4), {"weight": (m.weight, conv_weight), "bias": (m.bias, same)})

transposed_weight = lambda t: t.permute(0, *range(2, t.dim()), 1).reshape(t.shape[0], -1)
for name, dims, kw in [
    ("convt1d", 1, dict(kernel_size=3, stride=2, padding=1, output_padding=1)),
    ("convt2d", 2, dict(kernel_size=3, stride=2, padding=1, dilation=2, groups=2)),
    ("convt3d", 3, dict(kernel_size=2, stride=2)),
]:
    m = [nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d][dims - 1](4, 6, **kw)
    run(name, m, rand(2, *[4, 3, 3][:dims], 4), {"weight": (m.weight, transposed_weight), "bias": (m.bias, same)})

# Fold adds windows back together.
fx = rand(2, 3, 3, 2, 2, 2)  # [batch, rows, columns, height, width, channels]
unary("fold", lambda v: cl(F.fold(v.permute(0, 5, 3, 4, 1, 2).reshape(2, 8, 9), (5, 5), 2, padding=1, stride=2)), fx)
unary("unfold", lambda v: F.unfold(cf(v), (2, 3), dilation=2, padding=1, stride=2)
      .reshape(2, 3, 2, 3, 4, 2).permute(0, 4, 5, 2, 3, 1), rand(2, 7, 6, 3))

# Pooling
for dims, shape in [(1, (9,)), (2, (7, 9)), (3, (5, 6, 7))]:
    x = rand(2, *shape, 3)
    mp = [F.max_pool1d, F.max_pool2d, F.max_pool3d][dims - 1]
    ap = [F.avg_pool1d, F.avg_pool2d, F.avg_pool3d][dims - 1]
    am = [F.adaptive_max_pool1d, F.adaptive_max_pool2d, F.adaptive_max_pool3d][dims - 1]
    aa = [F.adaptive_avg_pool1d, F.adaptive_avg_pool2d, F.adaptive_avg_pool3d][dims - 1]
    unary(f"pool.max{dims}", lambda v: cl(mp(cf(v), 3, 2, 1)), x)
    unary(f"pool.max_dilated{dims}", lambda v: cl(mp(cf(v), 2, 1, 0, 2)), x)
    unary(f"pool.avg{dims}", lambda v: cl(ap(cf(v), 3, 2, 1)), x)
    unary(f"pool.avg_nopad{dims}", lambda v: cl(ap(cf(v), 3, 2, 1, count_include_pad=False)), x)
    unary(f"pool.adaptive_max{dims}", lambda v: cl(am(cf(v), [4, 3, 2][:dims])), x)
    unary(f"pool.adaptive_avg{dims}", lambda v: cl(aa(cf(v), [4, 3, 2][:dims])), x)
    positive = rand(2, *shape, 3, low=0.1, high=2)
    if dims < 3:
        lp = [F.lp_pool1d, F.lp_pool2d][dims - 1]
        unary(f"pool.lp2_{dims}", lambda v: cl(lp(cf(v), 2, 2)), positive)
        unary(f"pool.lp3_{dims}", lambda v: cl(lp(cf(v), 3, 3, 2)), positive)
    else:
        unary(f"pool.lp2_{dims}", lambda v: cl(F.lp_pool3d(cf(v), 2, 2)), positive)
    mpi = [F.max_pool1d, F.max_pool2d, F.max_pool3d][dims - 1]
    up = [F.max_unpool1d, F.max_unpool2d, F.max_unpool3d][dims - 1]
    pooled, indices = mpi(cf(x), 2, return_indices=True)
    case(f"pool.indices{dims}", {"x": x}, {"y": cl(indices).float()})
    unary(f"pool.unpool{dims}", lambda v: cl(up(cf(v), indices, 2, output_size=list(shape))), cl(pooled).detach())

# Padding, upsampling, shuffles
for mode, torch_mode in [("zero", "constant"), ("constant", "constant"), ("reflect", "reflect"), ("replicate", "replicate"), ("circular", "circular")]:
    for dims, shape, pad in [(1, (5,), (2, 1)), (2, (4, 5), (2, 1, 1, 3)), (3, (3, 4, 5), (1, 2, 2, 0, 1, 1))]:
        value = {"value": 0.5} if mode == "constant" else {}
        unary(f"pad.{mode}{dims}", lambda v: cl(F.pad(cf(v), pad, mode=torch_mode, **value)), rand(2, *shape, 3))
for dims, shape, size, name in [(1, (4,), (9,), "linear"), (2, (3, 4), (7, 6), "bilinear"), (3, (2, 3, 2), (5, 4, 3), "trilinear")]:
    x = rand(2, *shape, 3)
    unary(f"up.nearest{dims}", lambda v: cl(F.interpolate(cf(v), size=size, mode="nearest")), x)
    unary(f"up.linear{dims}", lambda v: cl(F.interpolate(cf(v), size=size, mode=name, align_corners=False)), x)
    unary(f"up.aligned{dims}", lambda v: cl(F.interpolate(cf(v), size=size, mode=name, align_corners=True)), x)
    unary(f"up.shrink{dims}", lambda v: cl(F.interpolate(cf(v), size=[2, 2, 2][:dims], mode=name, align_corners=False)), rand(2, *[5, 7, 3][:dims], 3))
unary("shuffle.pixel", lambda v: cl(F.pixel_shuffle(cf(v), 2)), rand(2, 3, 4, 8))
unary("shuffle.unpixel", lambda v: cl(F.pixel_unshuffle(cf(v), 2)), rand(2, 4, 6, 3))
unary("shuffle.channel", lambda v: cl(F.channel_shuffle(cf(v), 3)), rand(2, 2, 3, 6))

# Normalization
affine = lambda m: {"scale": (m.weight, same), "offset": (m.bias, same)}


def randomize(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(rand(*p.shape, low=0.3, high=1.5))
    return m


for dims, shape in [(1, (6,)), (2, (3, 4)), (3, (2, 3, 2))]:
    cls = [nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d][dims - 1]
    m = randomize(cls(3))
    first = rand(4, *shape, 3, low=-2, high=4)
    m.train()
    run(f"norm.batch_train{dims}", m, first, affine(m))
    case(f"norm.batch_record{dims}", {"x": first, "scale": m.weight, "offset": m.bias},
         {"mean": m.running_mean, "variance": m.running_var})
    m.eval()
    run(f"norm.batch_eval{dims}", m, rand(4, *shape, 3), affine(m),
        extra={"mean": m.running_mean, "variance": m.running_var})
    inm = [nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d][dims - 1](3)
    unary(f"norm.instance{dims}", lambda v: cl(inm(cf(v))), rand(2, *[max(s, 2) for s in shape], 3))
m = randomize(nn.GroupNorm(2, 6))
run("norm.group", m, rand(3, 4, 5, 6), affine(m))
m = randomize(nn.LayerNorm(6))
run("norm.layer", m, rand(3, 4, 6), affine(m), **identity)
m = randomize(nn.RMSNorm(6, eps=1e-5))
run("norm.rms", m, rand(3, 4, 6), {"scale": (m.weight, same)}, **identity)
for size in (2, 3, 5):
    unary(f"norm.local{size}", lambda v: cl(F.local_response_norm(cf(v), size, alpha=0.5, beta=0.6, k=1.5)), rand(2, 3, 4, 7, low=-2, high=2))

# Embeddings
ids = torch.tensor([[1, 4, 1], [0, 2, 5]])
for mode in ("sum", "mean", "max"):
    m = nn.EmbeddingBag(6, 3, mode=mode)
    y = m(ids)
    w = rand(*y.shape)
    (y * w).sum().backward()
    case("embedding_bag." + mode, {"table": m.weight, "ids": ids, "w": w}, {"y": y, "gtable": m.weight.grad})


# Recurrent
def recurrent_weights(kind, ih, hh, bih, bhh):
    h = hh.shape[1]
    if kind == "gru":
        bias = torch.cat([bih[: 2 * h] + bhh[: 2 * h], bih[2 * h:]])
        return {"input": ih.t(), "hidden": hh.t(), "bias": bias, "hbias": bhh[2 * h:]}
    return {"input": ih.t(), "hidden": hh.t(), "bias": bih + bhh}


def recurrent_grads(kind, m, suffix):
    ih, hh, bih, bhh = (getattr(m, n + suffix) for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
    weights = recurrent_weights(kind, ih, hh, bih, bhh)
    h = hh.shape[1]
    # A bias that stands for two of PyTorch's has the gradient of either.
    grads = {"input": ih.grad.t(), "hidden": hh.grad.t()}
    if kind == "gru":
        grads["bias"] = bih.grad
        grads["hbias"] = bhh.grad[2 * h:]
    else:
        grads["bias"] = bih.grad
    return weights, grads


for kind, cls in [("rnn", nn.RNNCell), ("relu", nn.RNNCell), ("lstm", nn.LSTMCell), ("gru", nn.GRUCell)]:
    m = cls(3, 4, **({"nonlinearity": "relu"} if kind == "relu" else {}))
    x = leaf(rand(5, 3))
    h = leaf(rand(5, 4))
    c = leaf(rand(5, 4))
    y = torch.cat(m(x, (h, c)), 1) if kind == "lstm" else m(x, h)
    w = rand(*y.shape)
    (y * w).sum().backward()
    weights, grads = recurrent_grads(kind, m, "")
    state = torch.cat([h, c], 1) if kind == "lstm" else h
    gstate = torch.cat([h.grad, c.grad], 1) if kind == "lstm" else h.grad
    case("cell." + kind, {"x": x, "state": state, "w": w, **weights},
         {"y": y, "gx": x.grad, "gstate": gstate, **{"g" + k: v for k, v in grads.items()}})

for kind, cls in [("rnn", nn.RNN), ("lstm", nn.LSTM), ("gru", nn.GRU)]:
    for layers, both in [(1, False), (2, True), (3, False)]:
        m = cls(3, 4, num_layers=layers, bidirectional=both, batch_first=True)
        sides = 2 if both else 1
        x = leaf(rand(2, 5, 3))
        h = leaf(rand(layers * sides, 2, 4))
        c = leaf(rand(layers * sides, 2, 4))
        y, final = m(x, (h, c) if kind == "lstm" else h)
        state = torch.cat([h, c], 2) if kind == "lstm" else h
        final = torch.cat(final, 2) if kind == "lstm" else final
        w = rand(*y.shape)
        wf = rand(*final.shape)
        ((y * w).sum() + (final * wf).sum()).backward()
        inputs = {"x": x, "state": state, "w": w, "wf": wf}
        out = {"y": y, "final": final, "gx": x.grad,
               "gstate": torch.cat([h.grad, c.grad], 2) if kind == "lstm" else h.grad}
        index = 0
        for layer in range(layers):
            for side in range(sides):
                weights, grads = recurrent_grads(kind, m, f"_l{layer}" + ("_reverse" if side else ""))
                inputs.update({f"{k}{index}": v for k, v in weights.items()})
                out.update({f"g{k}{index}": v for k, v in grads.items()})
                index += 1
        case(f"recurrent.{kind}.{layers}.{sides}", inputs, out)


# Attention and transformers
def dense(prefix, weight, bias, grad=False):
    take = (lambda t: t.grad) if grad else (lambda t: t)
    return {prefix + "weight": take(weight).t(), prefix + "bias": take(bias)}


def attention_params(prefix, m, grad=False):
    e = m.embed_dim
    out = {}
    if m._qkv_same_embed_dim:
        src = m.in_proj_weight.grad if grad else m.in_proj_weight
        parts = [src[:e], src[e: 2 * e], src[2 * e:]]
    else:
        parts = [(p.grad if grad else p) for p in (m.q_proj_weight, m.k_proj_weight, m.v_proj_weight)]
    bias = m.in_proj_bias.grad if grad else m.in_proj_bias
    for i, key in enumerate(("query.", "key.", "value.")):
        out[prefix + key + "weight"] = parts[i].t()
        out[prefix + key + "bias"] = bias[i * e: (i + 1) * e]
    out.update(dense(prefix + "output.", m.out_proj.weight, m.out_proj.bias, grad))
    return out


def grads(params):
    return {"g" + k: v for k, v in params.items()}


for name, kdim, vdim in [("same", None, None), ("different", 3, 5)]:
    m = nn.MultiheadAttention(8, 2, kdim=kdim, vdim=vdim, batch_first=True)
    q, k, v = leaf(rand(2, 3, 8)), leaf(rand(2, 5, kdim or 8)), leaf(rand(2, 5, vdim or 8))
    mask = rand(3, 5)
    mask[1, 2] = float("-inf")
    padding = torch.zeros(2, 5)
    padding[1, 4] = 1
    y, weights = m(q, k, v, attn_mask=mask,
                   key_padding_mask=torch.zeros(2, 5).masked_fill(padding.bool(), float("-inf")))
    w = rand(*y.shape)
    (y * w).sum().backward()
    case("attention." + name,
         {"q": q, "k": k, "v": v, "mask": mask, "padding": padding, "w": w, **attention_params("", m)},
         {"y": y, "weights": weights, "gq": q.grad, "gk": k.grad, "gv": v.grad,
          **grads(attention_params("", m, True))})


def norm_params(prefix, m, grad=False):
    take = (lambda t: t.grad) if grad else (lambda t: t)
    return {prefix + "scale": take(m.weight), prefix + "offset": take(m.bias)}


def feed_params(prefix, layer, grad=False):
    return {**dense(prefix + "expand.", layer.linear1.weight, layer.linear1.bias, grad),
            **dense(prefix + "contract.", layer.linear2.weight, layer.linear2.bias, grad)}


def encoder_params(prefix, layer, grad=False):
    return {**attention_params(prefix + "attention.", layer.self_attn, grad), **feed_params(prefix, layer, grad),
            **norm_params(prefix + "norm1.", layer.norm1, grad), **norm_params(prefix + "norm2.", layer.norm2, grad)}


def decoder_params(prefix, layer, grad=False):
    return {**encoder_params(prefix, layer, grad),
            **attention_params(prefix + "memory.", layer.multihead_attn, grad),
            **norm_params(prefix + "norm3.", layer.norm3, grad)}


causal = torch.zeros(3, 3).masked_fill(torch.triu(torch.ones(3, 3), 1).bool(), float("-inf"))
for name, first, activation in [("post", False, "relu"), ("pre", True, "gelu")]:
    options = dict(d_model=8, nhead=2, dim_feedforward=12, dropout=0.0, activation=activation,
                   batch_first=True, norm_first=first)
    m = nn.TransformerEncoderLayer(**options)
    x = leaf(rand(2, 3, 8))
    y = m(x, src_mask=causal)
    w = rand(*y.shape)
    (y * w).sum().backward()
    case("transformer.encoder." + name, {"x": x, "mask": causal, "w": w, **encoder_params("", m)},
         {"y": y, "gx": x.grad, **grads(encoder_params("", m, True))})

    m = nn.TransformerDecoderLayer(**options)
    x, memory = leaf(rand(2, 3, 8)), leaf(rand(2, 5, 8))
    y = m(x, memory, tgt_mask=causal)
    w = rand(*y.shape)
    (y * w).sum().backward()
    case("transformer.decoder." + name,
         {"x": x, "memory": memory, "mask": causal, "w": w, **decoder_params("", m)},
         {"y": y, "gx": x.grad, "gmemory": memory.grad, **grads(decoder_params("", m, True))})

m = nn.Transformer(d_model=8, nhead=2, num_encoder_layers=2, num_decoder_layers=2, dim_feedforward=12,
                   dropout=0.0, batch_first=True)
source, target = leaf(rand(2, 5, 8)), leaf(rand(2, 3, 8))
y = m(source, target, tgt_mask=causal)
w = rand(*y.shape)
(y * w).sum().backward()


def whole(grad=False):
    out = {}
    for i in range(2):
        out.update(encoder_params(f"encoder{i}.", m.encoder.layers[i], grad))
        out.update(decoder_params(f"decoder{i}.", m.decoder.layers[i], grad))
    out.update(norm_params("encoder.", m.encoder.norm, grad))
    out.update(norm_params("decoder.", m.decoder.norm, grad))
    return out


case("transformer.whole", {"source": source, "target": target, "mask": causal, "w": w, **whole()},
     {"y": y, "gsource": source.grad, "gtarget": target.grad, **grads(whole(True))})

# Adaptive softmax. PyTorch's tail layers have no bias, and neither does its head by default.
m = nn.AdaptiveLogSoftmaxWithLoss(16, 20, [4, 10], div_value=4.0)
x = leaf(rand(6, 16))
target = torch.tensor([0, 3, 4, 9, 12, 19])
out = m(x, target)
out.loss.backward()
params = {"head.weight": m.head.weight.t()}
g = {"ghead.weight": m.head.weight.grad.t()}
for i, tail in enumerate(m.tail):
    params[f"projection{i}.weight"] = tail[0].weight.t()
    params[f"output{i}.weight"] = tail[1].weight.t()
    g[f"gprojection{i}.weight"] = tail[0].weight.grad.t()
    g[f"goutput{i}.weight"] = tail[1].weight.grad.t()
case("adaptive_softmax", {"x": x, "target": target, **params},
     {"loss": out.loss, "log": m.log_prob(x), "predict": m.predict(x).float(), "gx": x.grad, **g})

# Utilities
grads_in = [rand(3, 2, low=-5, high=5), rand(4, low=-5, high=5)]
for kind in (1.0, 2.0, float("inf")):
    params = [nn.Parameter(torch.zeros_like(t)) for t in grads_in]
    for p, t in zip(params, grads_in):
        p.grad = t.clone()
    total = utils.clip_grad_norm_(params, 1.5, norm_type=kind)
    name = "inf" if kind == float("inf") else str(int(kind))
    case("util.clip_norm." + name, {"a": grads_in[0], "b": grads_in[1]},
         {"norm": total, "a": params[0].grad, "b": params[1].grad})
clipped = [nn.Parameter(torch.zeros_like(t)) for t in grads_in]
for p, t in zip(clipped, grads_in):
    p.grad = t.clone()
utils.clip_grad_value_(clipped, 2.0)
case("util.clip_value", {"a": grads_in[0], "b": grads_in[1]}, {"a": clipped[0].grad, "b": clipped[1].grad})

m = utils.parametrizations.weight_norm(nn.Linear(4, 3, bias=False))
v = m.parametrizations.weight.original1
g_ = m.parametrizations.weight.original0
case("util.weight_norm", {"v": v.t(), "magnitude": g_.reshape(-1)}, {"y": m.weight.t()})
matrix = rand(5, 4)
case("util.spectral_norm", {"x": matrix}, {"y": matrix / torch.linalg.matrix_norm(matrix, 2)})

from torch.nn.utils import prune

weight = rand(4, 5)


def pruned(method, **kw):
    m = nn.Linear(5, 4, bias=False)
    with torch.no_grad():
        m.weight.copy_(weight)
    method(m, "weight", **kw)
    return m.weight_mask


case("util.prune_l1", {"x": weight}, {"y": pruned(prune.l1_unstructured, amount=0.3)})
for n, amount, dim in [(2, 0.4, 0), (1, 0.5, 1)]:
    case(f"util.prune_structured{n}", {"x": weight}, {"y": pruned(prune.ln_structured, amount=amount, n=n, dim=dim)})
other = rand(3, 3)
m1, m2 = nn.Linear(5, 4, bias=False), nn.Linear(3, 3, bias=False)
with torch.no_grad():
    m1.weight.copy_(weight)
    m2.weight.copy_(other)
prune.global_unstructured([(m1, "weight"), (m2, "weight")], pruning_method=prune.L1Unstructured, amount=0.35)
case("util.prune_global", {"x": weight, "other": other}, {"y": m1.weight_mask, "z": m2.weight_mask})

bn = randomize(nn.BatchNorm1d(3))
bn.running_mean.copy_(rand(3))
bn.running_var.copy_(rand(3, low=0.2, high=2))
bn.eval()
lin = nn.Linear(4, 3).eval()
fused = utils.fuse_linear_bn_eval(lin, bn)
case("util.fuse", {**dense("", lin.weight, lin.bias), "scale": bn.weight, "offset": bn.bias,
                   "mean": bn.running_mean, "variance": bn.running_var}, dense("", fused.weight, fused.bias))

seqs = [rand(2, 3), rand(4, 3), rand(1, 3)]
case("util.pad_sequence", {"a": seqs[0], "b": seqs[1], "c": seqs[2]},
     {"y": utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=7.0)})

with open(sys.argv[1], "w") as f:
    json.dump(CASES, f)
print(len(CASES), "cases, torch", torch.__version__)
