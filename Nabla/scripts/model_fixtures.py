#!/usr/bin/env python3
"""Writes `transformers`' scores and greedy tokens for Tests/NablaTests/LanguageModelTests.swift.

Needs `torch` and `transformers`. The first argument is a folder to write into. Each further one
is a model folder already on disk; nothing is downloaded. Two tiny random models, one Llama-style
and one Qwen2-style, are made as well.

    python3 scripts/model_fixtures.py /tmp/models ~/Library/Caches/Nabla/hub/HuggingFaceTB/SmolLM2-135M-Instruct
    NABLA_MODEL_FIXTURES=/tmp/models/fixtures.json scripts/swiftw test -c release --filter LanguageModelFixtures
"""
import json
import os
import sys
import time

import torch
import transformers
from transformers import (AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM,
                          Qwen2Config, Qwen2ForCausalLM)

out, folders = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
torch.set_num_threads(4)

tiny = dict(vocab_size=97, hidden_size=48, intermediate_size=80, num_hidden_layers=3,
            num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=128,
            initializer_range=0.2, eos_token_id=None, bos_token_id=None)
made = {
    "tiny-llama": LlamaForCausalLM(LlamaConfig(**tiny, attention_bias=True, tie_word_embeddings=False,
                                               rope_theta=500.0, rms_norm_eps=1e-6)),
    "tiny-qwen2": Qwen2ForCausalLM(Qwen2Config(**tiny, tie_word_embeddings=True, use_sliding_window=False)),
}
for name, model in made.items():
    # Initialization leaves the biases at zero, which would hide a bias that is not applied.
    with torch.no_grad():
        for key, value in model.named_parameters():
            if key.endswith("bias"):
                value.normal_(0, 0.3)
    model.generation_config.eos_token_id = None
    model.save_pretrained(os.path.join(out, name), max_shard_size="40KB")
    folders.append(os.path.join(out, name))

models = []
for folder in folders:
    model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32, local_files_only=True)
    model.eval()
    if os.path.exists(os.path.join(folder, "tokenizer.json")):
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        chat = lambda q: tokenizer.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_dict=False)
        prompts = [chat("What is the capital of France?"),
                   chat("Write a Swift function that adds two numbers."),
                   tokenizer.encode("The quick brown fox"),
                   chat("Count from one to ten."),
                   # Longer than the parts a prompt is read in.
                   tokenizer.encode("The rain in Spain stays mainly in the plain. " * 70)]
        length = 100
    else:
        prompts = [torch.randint(0, 97, (n,)).tolist() for n in (1, 2, 9, 33)]
        length = 60
    entry = {"folder": os.path.abspath(folder), "prompts": prompts, "logits": [], "greedy": [], "penalized": [], "seconds": []}
    for i, prompt in enumerate(prompts):
        ids = torch.tensor([prompt])
        with torch.no_grad():
            entry["logits"].append(model(ids).logits[0, -1].tolist())
            start = time.time()
            # A model's own settings may add a repetition penalty, so it is always stated.
            greedy = dict(attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=length,
                          pad_token_id=0, temperature=None, top_p=None, top_k=None)
            full = model.generate(ids, repetition_penalty=1.0, **greedy)
            entry["seconds"].append(time.time() - start)
            entry["penalized"].append(model.generate(ids, repetition_penalty=1.3, **greedy)[0, len(prompt):].tolist())
        entry["greedy"].append(full[0, len(prompt):].tolist())
    models.append(entry)
    print(os.path.basename(folder), "prompts", [len(p) for p in prompts], "seconds", [round(s, 2) for s in entry["seconds"]])

with open(os.path.join(out, "fixtures.json"), "w") as file:
    json.dump({"models": models}, file)
print("torch", torch.__version__, "transformers", transformers.__version__)
