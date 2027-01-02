#!/usr/bin/env python3
"""Writes the outputs of Hugging Face's Llama layers for Tests/NablaTests/LanguageBlockTests.swift.

Needs `torch` and `transformers`; no model is downloaded.

    python3 scripts/llm_fixtures.py /tmp/llm.json
    NABLA_LLM_FIXTURES=/tmp/llm.json scripts/swiftw test -c release --filter LanguageFixtures
"""
import json
import sys

import torch
import transformers
from transformers import LlamaConfig
from transformers.generation.logits_process import (
    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

torch.manual_seed(1)
config = LlamaConfig(
    hidden_size=64, num_attention_heads=8, num_key_value_heads=2, intermediate_size=96,
    num_hidden_layers=1, attention_bias=True, rms_norm_eps=1e-5, rope_theta=10000.0)
config._attn_implementation = "eager"
layer = LlamaDecoderLayer(config, layer_idx=0).eval()
rotary = LlamaRotaryEmbedding(config)
tensors = {}


def keep(name, value):
    tensors[name] = {"shape": list(value.shape), "data": value.detach().flatten().tolist()}


with torch.no_grad():
    for name, parameter in layer.named_parameters():
        if "norm" in name:
            parameter.uniform_(0.5, 1.5)
        else:
            # Values that Float16 holds exactly, so that one reference serves both widths.
            parameter.copy_((torch.randn_like(parameter) * 0.15).half().float())
        # Nabla's weights are [inputs, outputs].
        keep(name, parameter.t() if parameter.dim() == 2 else parameter)

    x = torch.randn(2, 7, 64)
    positions = torch.arange(7)[None]
    embeddings = rotary(x, positions)
    mask = torch.full((2, 1, 7, 7), float("-inf")).triu(1)
    keep("input", x)
    keep("norm", layer.input_layernorm(x))
    keep("mlp", layer.mlp(x))
    attended = layer.self_attn(x, position_embeddings=embeddings, attention_mask=mask)[0]
    keep("attention", attended)
    out = layer(x, position_embeddings=embeddings, attention_mask=mask, position_ids=positions)
    keep("block", out[0] if isinstance(out, tuple) else out)

    # The rotation alone, at later positions.
    q = torch.randn(1, 2, 5, 8)
    cos, sin = rotary(x, torch.arange(100, 105)[None])
    half = q.shape[-1] // 2
    turned = torch.cat((-q[..., half:], q[..., :half]), -1)
    keep("rope_input", q)
    keep("rope", q * cos[:, None] + turned * sin[:, None])

    logits = torch.randn(3, 40) * 3
    keep("logits", logits)
    settings = [(1.0, 0, 1.0), (0.7, 0, 1.0), (1.0, 5, 1.0), (1.0, 0, 0.9), (0.8, 20, 0.5),
                (1.5, 1, 1.0), (1.0, 0, 0.0), (2.0, 100, 0.99)]
    for i, (temperature, top_k, top_p) in enumerate(settings):
        scores = logits.clone()
        ids = torch.zeros(3, 1, dtype=torch.long)
        if temperature != 1.0:
            scores = TemperatureLogitsWarper(temperature)(ids, scores)
        if top_k:
            scores = TopKLogitsWarper(top_k)(ids, scores)
        if top_p < 1.0:
            scores = TopPLogitsWarper(top_p)(ids, scores)
        keep(f"probabilities{i}", scores.softmax(-1))

with open(sys.argv[1], "w") as file:
    json.dump({"tensors": tensors, "settings": settings}, file)
print(len(tensors), "tensors, torch", torch.__version__, "transformers", transformers.__version__)
