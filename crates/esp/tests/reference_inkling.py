# Copyright 2026 Mark Alan Boykin
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

"""Reference fixtures for the Inkling 2 Mini checkpoint reader (inkling-body P1).

Expert weights are decoded by transformers' own load-time operation and the
tokenizer is the reference's. Run with the reference environment (D16):

    python reference_inkling.py MODEL_DIR OUTPUT_JSON
"""
import hashlib
import json
from pathlib import Path
import sys

import tokenizers
import torch
import transformers
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

# (layer, expert): NVFP4 layers 0 to 19, MXFP8 layers 20 to 23.
SAMPLES = [(0, 0), (7, 127), (19, 64), (20, 5), (23, 127)]
TEXTS = [
    "The capital of France is",
    "  leading spaces, and\ttabs\n\nand blank lines\r\n",
    "I'm sure they'll say it's what we've done; don't you?",
    "3.14159 and 2026-11-29 and 0x1F and 1,000,000",
    "fn main() { println!(\"{}\", a[i] + b[j]); } // comment",
    "naïve café, Ångström, straße, ﬁnance",
    "日本語のテキストと中文文本 and 한국어",
    "emoji \U0001f642\U0001f44d\U0001f3fd and symbols ±≠∞ →",
    "<|message_user|><|content_text|>Which?<|endoftext|>",
    "<|content_model_end_sampling|> and <|unused|>",
    "",
    " ",
    "trailing   ",
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def bits(tensor):
    """The little-endian bf16 bytes of a tensor the reference made."""
    assert tensor.dtype == torch.bfloat16
    return tensor.contiguous().view(torch.int16).numpy().tobytes()


def expert(weights, layer, index):
    dequantize, rows = Inkling2LoopDequantizeExperts(), {}
    for name, interleave in (("w13_weight", True), ("w2_weight", False)):
        base = f"model.llm.layers.{layer}.mlp.experts.{name}"
        patterns = [base, base + "_scale", base + "_amax", base + "_outer_scale_denominator"]
        tensors = {}
        for pattern in patterns:
            if pattern in weights.keys():
                whole = pattern.endswith("_denominator")
                tensors[pattern] = weights.get_tensor(pattern) if whole else weights.get_slice(pattern)[index : index + 1]
        out = dequantize.convert(tensors, patterns, ["x"])["x"]
        if interleave:
            out = Interleave(dim=1).convert({"x": out}, ["x"], ["x"])["x"]
        rows[name] = {
            "shape": list(out.shape[1:]),
            "bf16_sha256": hashlib.sha256(bits(out[0])).hexdigest(),
            "first": out[0].flatten()[:8].float().tolist(),
            "sum_abs": out[0].float().abs().sum(dtype=torch.float64).item(),
        }
    return rows


def main(directory, destination):
    directory = Path(directory)
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    (weight_file,) = set(index["weight_map"].values())
    tokenizer = AutoTokenizer.from_pretrained(directory)
    texts = []
    for text in TEXTS:
        ids = tokenizer.encode(text, add_special_tokens=False)
        texts.append({"text": text, "ids": ids, "decoded": tokenizer.decode(ids, skip_special_tokens=False)})
    with safe_open(directory / weight_file, framework="pt") as weights:
        tensors = len(weights.keys())
        experts = [
            {"layer": layer, "expert": index, **expert(weights, layer, index)} for layer, index in SAMPLES
        ]
    fixture = {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "artifacts": {name: sha256(directory / name) for name in ("config.json", "tokenizer.json")},
        "weight_file": weight_file,
        "weight_sha256": "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
        "tensors": tensors,
        "texts": texts,
        "experts": experts,
    }
    Path(destination).write_text(json.dumps(fixture, indent=1, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
