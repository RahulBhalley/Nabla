#!/usr/bin/env python3
"""Writes Hugging Face's token ids for Tests/NablaTests/TokenizerTests.swift.

Needs `transformers`. Give it a folder that holds one folder per model, each with that model's
`tokenizer.json` and `tokenizer_config.json`. Nothing is downloaded.

    python3 scripts/tokenizer_fixtures.py ~/Library/Caches/Nabla/tokenizers /tmp/tok.json
    NABLA_TOKENIZER_FIXTURES=/tmp/tok.json scripts/swiftw test -c release --filter TokenizerFixtures
"""
import json
import os
import random
import sys

import transformers
from transformers import AutoTokenizer

folder, out = sys.argv[1], sys.argv[2]
random.seed(0)

hand = [
    "", " ", "  ", "a", " a", "Hello, world!", "I'm here; you're there. IT'S FINE'LL 'D",
    "line\nbreak\r\n\r\ntab\there   trailing   ", "\n\n\n", "    def f(x):\n        return x**2  # square\n",
    "if (a != b && c >= 10) { return \"x\\n\"; } // done", "SELECT * FROM t WHERE id=12345678;",
    "3.14159 1,000,000 ½ ² Ⅻ ٣٤٥ ९ 𝟘", "😀🎉👨‍👩‍👧‍👦 🇮🇳 👍🏽", "नमस्ते दुनिया", "你好，世界。こんにちは 안녕하세요",
    "مرحبا بالعالم", "Привет, мир!", "Γειά σου", "שלום", "ไทยภาษา", "Å A\u030a é e\u0301 \u212b",
    "zero\u200bwidth \u00a0nbsp \u2003em \u3000ideo \u000bvt \u000cff \u0085nel \u2028ls \u001cfs",
    "<|im_start|>user\nhi<|im_end|>", "<|endoftext|>", "a<|endoftext|><|endoftext|>b", "<|im_start|",
    "<tool_call>x</tool_call> <|fim_prefix|>", "x" * 3000, "ab" * 1500, " word" * 800, "=" * 500,
    "https://example.com/a-b_c?d=1&e=%20#f", "'''\"\"\"```", "ſ 'ſ 'S 'Ｓ", "\ufeffbom", "\0null\0",
]
pool = (list("abcdefghij XYZ0123456789.,;:!?'\"()[]{}<>|_-+=*/\\#@$%^&~`") * 3
        + [" ", "  ", "\n", "\t", "\r", "\u00a0", "\u000b", "\u0085", "\u200d", "\u0301", "\u030a",
           "é", "ß", "İ", "ﬁ", "中", "の", "한", "क", "्", "ع", "я", "😀", "🏽", "𝔘", "½", "²", "٣",
           "'s", "'t", "'re", "'LL", "<|im_end|>", "<|endoftext|>", "<|", "|>", " the", "ing", "tion"])
texts = hand + ["".join(random.choice(pool) for _ in range(random.randint(1, 60))) for _ in range(3000)]
# Random characters from everywhere, surrogates aside.
for _ in range(1000):
    scalars = [random.choice([random.randint(0, 0x2FFF), random.randint(0, 0x10FFFF)]) for _ in range(12)]
    texts.append("".join(chr(s) for s in scalars if not 0xD800 <= s <= 0xDFFF))
# Ordinary prose, if the example datasets are there.
data = os.path.expanduser("~/Library/Caches/Nabla")
for root, _, files in os.walk(data):
    for name in sorted(files):
        if name in ("valid.txt", "val.de", "val.en"):
            with open(os.path.join(root, name), encoding="utf-8") as file:
                lines = file.read().split("\n")
            texts += ["\n".join(lines[i:i + 5]) for i in range(0, min(len(lines), 2000), 5)]

conversations = [
    [{"role": "user", "content": "Why is the sky blue?"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi 👋"},
     {"role": "assistant", "content": "Hello."}, {"role": "user", "content": ""}],
]
models = {}
for name in sorted(os.listdir(folder)):
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(folder, name), local_files_only=True)
    ids = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    # Decoding ids that no text would give, which often breaks characters apart.
    odd = [[random.randrange(len(tokenizer)) for _ in range(8)] for _ in range(500)]
    entry = {
        "ids": ids,
        "decoded": [tokenizer.decode(i, clean_up_tokenization_spaces=False) for i in ids],
        "odd": odd,
        "oddDecoded": [tokenizer.decode(i, clean_up_tokenization_spaces=False) for i in odd],
        "chats": [],
    }
    if tokenizer.chat_template:
        for messages in conversations:
            for prompt in (True, False):
                entry["chats"].append({
                    "messages": [[m["role"], m["content"]] for m in messages], "prompt": prompt,
                    "text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=prompt)})
    models[name] = entry

with open(out, "w") as file:
    json.dump({"folder": os.path.abspath(folder), "texts": texts, "models": models}, file)
print(len(texts), "texts,", ", ".join(models), "- transformers", transformers.__version__)
