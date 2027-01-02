# Plan: loading and running published models

## Goal

```swift
let model = try await LanguageModel.load("HuggingFaceTB/SmolLM2-135M-Instruct")
print(model.generate("Why is the sky blue?", maxTokens: 100))
```

Then the same for image generation, and a way back out, so that a model trained or fine-tuned in
Nabla opens in Hugging Face tools and Ollama.

## Rules

- Everything is ours: readers, tokenizers, layers, kernels. Swift and Foundation only.
- A file from the internet is untrusted: check every offset, size and shape before reading.
- No pickle files (`.bin`, `.pt`, `.ckpt`): loading one can run code.
- Each step is checked against the reference implementation, number by number, before the next.

## Formats

| Format | Used by | Plan |
|---|---|---|
| safetensors, single or sharded | Hugging Face, diffusers, MLX, Ollama import | read and write, first |
| GGUF | Ollama, llama.cpp, LM Studio | read in step 6, write in step 7 |
| GPTQ, AWQ (inside safetensors) | quantized Hub models | later, if wanted |
| ONNX | graph exchange | later, see "Model structures" |
| pickle | old PyTorch checkpoints | not supported |

## How the pieces fit

```mermaid
flowchart LR
  Hub[Hugging Face repo] --> Files[config, tokenizer, weights]
  GGUF[GGUF file] --> Names[name mapping]
  Files --> Names
  Names --> Arch[architecture in Swift]
  Arch --> Gen[generate / fine-tune]
  Gen --> Out[save safetensors / GGUF]
  Out --> Ollama[Ollama and HF tools]
```

## Model structures

Neither safetensors nor GGUF stores the model's graph: only named tensors and a few settings. So a
structure cannot be generated from the weights. Instead:

1. Write each architecture family once in Swift. `config.json` picks it and sets the sizes. The
   Llama layout also covers SmolLM and Mistral; Qwen2 differs only in small ways.
2. `nabla inspect <repo>` prints the settings, tensors, memory needed and whether Nabla supports
   it, and can emit the Swift model declaration to edit.
3. Arbitrary graphs would need an ONNX importer. Decide after step 8.

## Steps

### 1. safetensors (done 2027-01-02)

- `SafeTensors` reader (memory mapped, one tensor at a time) and writer, plus the sharded
  `model.safetensors.index.json`.
- Layout: 8-byte header length, JSON header (at most 100 MB), then packed row-major data.
- Types: F32, F16, BF16, F64, I64, I32, I8, U8, BOOL. BF16 is converted on load.
- `saveSafeTensors` / `loadSafeTensors` on any model, by name. Today's `.weights` files store
  tensors by order only, so models need names: derive them from property names, with an override.
- Files: new `Sources/Nabla/SafeTensors.swift`, `Serialization.swift`.
- Done when: round trips are exact; damaged, overlapping and truncated files throw; Python's
  `safetensors` reads our files and we read its files.

### 2. Building blocks (done 2027-01-02)

- Have: RMSNorm, SiLU, GELU, GroupNorm, attention, convolutions.
- Add: rotary positions, grouped-query attention, a key-value cache, sampling (greedy,
  temperature, top-k, top-p), a GPU attention kernel.
- Memory: layers are `Float` only today. Let inference run in `Float16`, or a 1 GB checkpoint
  becomes 2 GB and image models do not fit.
- Done when: each block matches PyTorch within 1e-5.

### 3. Tokenizers (done 2027-01-02)

- Byte-level BPE from `tokenizer.json` (SmolLM2, Qwen, GPT-2), with special tokens and the ChatML
  template. SentencePiece-style and CLIP tokenizers later.
- Done when: token ids equal Hugging Face's on a test set with emoji, code, many scripts, long and
  empty text.

### 4. First LLM (done 2027-01-02)

- SmolLM2-135M-Instruct (269 MB), then Qwen2.5-0.5B-Instruct (988 MB).
- `LanguageModel` with `load(directory:)`, `generate` and token streaming.
- Done when: logits match `transformers` and 100 greedy tokens are identical. Record tokens per
  second and peak memory.

### 5. Download by name (done 2027-01-02)

- `load("owner/name")` fetches only the needed files into `~/Library/Caches/Nabla/hub`, resumes,
  verifies sizes and hashes, and works offline afterwards. A token is needed only for gated models
  and is never stored by us.
- A `nabla` command: `pull`, `run`, `inspect`.

### 6. GGUF reading and quantized inference (written 2027-01-02, llama.cpp comparison still to run)

- Version 3: metadata, tensor table, 32-byte default alignment.
- F32, F16, BF16 first, then Q8_0, Q4_0, Q4_K_M with GPU kernels that stay quantized in memory.
- Watch for: dimension order is reversed, and llama.cpp reorders some Llama attention weights.
- Read models already pulled by Ollama from `~/.ollama/models` (read only).
- Done when: outputs agree with llama.cpp on the same file.

### 7. Export and fine-tune

- Save in the Hugging Face layout (config, tokenizer, safetensors). Ollama imports that directly
  for supported architectures. Write GGUF too.
- LoRA fine-tuning, which is where a differentiable library stands out.
- Done when: `ollama create` runs a model fine-tuned in Nabla.

### 8. Image generation

- SD-Turbo in `Float16` (about 2.6 GB of files): CLIP text encoder, UNet, VAE decoder, Euler
  scheduler. One denoising step, so it is the cheapest real test.
- Then the VAE encoder, more schedulers, classifier-free guidance, Stable Diffusion 1.5, and
  training a small diffusion model on MNIST.
- Done when: every component matches `diffusers` on fixed inputs and the images match.
- FLUX is about 34 GB of weights and is out of reach on this Mac.

### 9. More families and being found

- Gemma, Phi, Mistral details; vision-language models later.
- README with a three-line example and measured speed, a Swift Package Index entry, and example
  models published to the Hub. Publishing anything needs Rahul's approval.

## Limits on this machine

- 16 GB of memory, with a 6 GB cap on what we run: models up to about 1 GB in `Float`, larger only
  once `Float16` or quantized.
- About 6 GB of free disk. Models and reference Python environments are fetched one at a time and
  removed afterwards. Every download is asked for first, with its size.

## Order

Steps 1 to 4 are the shortest path to a working chat with a published model. 5 to 7 make it easy
and connect it to Ollama. 8 is the largest and starts after 7, unless images matter more.
