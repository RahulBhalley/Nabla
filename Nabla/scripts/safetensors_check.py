#!/usr/bin/env python3
"""Checks Nabla's safetensors reader and writer against the `safetensors` library.

Needs `torch` and `safetensors`. Give it a new, empty folder, and optionally a real model file:

    python3 scripts/safetensors_check.py write /tmp/st
    NABLA_SAFETENSORS_INTEROP=/tmp/st [NABLA_SAFETENSORS_REAL=model.safetensors] \\
        scripts/swiftw test -c release --filter SafeTensorsInterop
    python3 scripts/safetensors_check.py check /tmp/st [model.safetensors]
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

mode, folder = sys.argv[1], sys.argv[2]
ours = lambda name: os.path.join(folder, name)

if mode == "write":
    torch.manual_seed(0)
    tensors = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        values = torch.randn(3, 5, dtype=torch.float64) * 100
        values[0, :4] = torch.tensor([float("inf"), float("-inf"), 0.0, 1e-7])
        tensors["float." + str(dtype).split(".")[1]] = values.to(dtype)
    for dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        low = 0 if dtype == torch.uint8 else -100
        tensors["int." + str(dtype).split(".")[1]] = torch.randint(low, 100, (7,), dtype=dtype)
    tensors["bool"] = torch.tensor([True, False, True])
    tensors["scalar"] = torch.tensor(2.5)
    tensors["empty"] = torch.zeros(0, 3)
    tensors["unicode é / name"] = torch.arange(4.0)
    save_file(tensors, ours("python.safetensors"), metadata={"format": "pt"})
    # What Nabla should read: every value, as text so that infinities survive JSON.
    with open(ours("expected.json"), "w") as file:
        json.dump({name: {"shape": list(t.shape), "values": [repr(float(v)) for v in t.flatten().tolist()]}
                   for name, t in tensors.items()}, file)
    sys.exit()

failures = 0
original = load_file(ours("python.safetensors"))
copy = load_file(ours("swift.safetensors"))
if original.keys() != copy.keys():
    failures += 1
    print("names differ", sorted(original.keys() ^ copy.keys()))
for name in original.keys() & copy.keys():
    a, b = original[name], copy[name]
    if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
        failures += 1
        print("differs:", name)
with safe_open(ours("swift.safetensors"), framework="pt") as file:
    if file.metadata() != {"format": "pt"}:
        failures += 1
        print("metadata differs", file.metadata())
print(f"{len(original)} tensors written by Nabla and read by Python, {failures} differ")

if len(sys.argv) > 3:
    with open(ours("real.json")) as file:
        found = json.load(file)
    wrong = 0
    with safe_open(sys.argv[3], framework="pt") as file:
        names = set(file.keys())
        for name in names:
            t = file.get_tensor(name).to(torch.float32)
            expected = [list(t.shape), t.double().sum().item(), t.double().abs().sum().item()]
            got = found.get(name)
            if got is None or got["shape"] != expected[0] or any(
                    abs(x - y) > 1e-9 * max(1, abs(y)) for x, y in zip(got["sums"], expected[1:])):
                wrong += 1
                print("real file differs:", name, got, expected)
    wrong += len(found.keys() - names)
    failures += wrong
    print(f"{len(names)} tensors in the real file, {wrong} differ")
sys.exit(1 if failures else 0)
