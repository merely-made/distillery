# Copyright 2026 Mark Alan Boykin
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""The published Inkling 2 Mini checkpoint run by the reference on fixed
prompts (inkling-body P2, D15), in float32 on the CPU.

The reference decodes every expert at load, 98 GB as float32. Here its expert
module is replaced by one with the same forward pass that reads an expert
from the file when a token is routed to it, decoding with the reference's own
load-time operation. Everything else is the reference unchanged.

    python -I reference_inkling_scores.py MODEL_DIR OUTPUT_JSON

Made with torch 2.15.0, transformers 5.25.1, safetensors 0.8.0.
"""

import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
import transformers.models.inkling2_loop.modeling_inkling2_loop as reference
from torch import nn
from transformers import AutoTokenizer
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

CONTINUATION = 8
HELD = 48  # experts kept decoded, 32 MB each
TOP = 5
# Fixed columns of the scores recorded beside the top ones.
SAMPLED = [0, 1, 2, 17, 198, 1000, 4096, 31337, 65535, 100000, 150000, 199999, 200005, 200006, 200057]
TEXTS = [
    "The capital of France is",
    "fn main() {\n    let total: u32 = (1..=10).sum();\n    println!(\"{}\", total);\n}\n",
    "In 1969, Apollo 11 landed on the Moon. The first person to walk on its surface was",
]
CHAT = [{"role": "user", "content": "Name the largest planet in the solar system."}]


class AsFloat32:
    """Tells the reference's decoder which type to produce."""

    def get_parameter(self, _name):
        return torch.empty(0, dtype=torch.float32)


TYPES = {"U8": torch.uint8, "F32": torch.float32, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn}


class Source:
    """Byte ranges of the weight file, read without mapping all 19.5 GB."""

    def __init__(self, path):
        self.file = open(path, "rb")
        length = int.from_bytes(self.file.read(8), "little")
        self.tensors = json.loads(self.file.read(length))
        self.tensors.pop("__metadata__", None)
        self.start = 8 + length
        self.names = set(self.tensors)
        self.held = OrderedDict()
        self.reads = 0

    def rows(self, name, first, count):
        """`count` items along the first dimension, from item `first`."""
        info = self.tensors[name]
        dtype, shape = TYPES[info["dtype"]], info["shape"]
        begin, end = info["data_offsets"]
        size = (end - begin) // shape[0]
        self.file.seek(self.start + begin + first * size)
        data = bytearray(self.file.read(count * size))
        return torch.frombuffer(data, dtype=dtype).reshape(count, *shape[1:])

    def expert(self, layer, index):
        key = (layer, index)
        if key in self.held:
            self.held.move_to_end(key)
            return self.held[key]
        decoded = []
        for name, interleave in (("w13_weight", True), ("w2_weight", False)):
            base = f"model.llm.layers.{layer}.mlp.experts.{name}"
            patterns = [base, base + "_scale", base + "_amax", base + "_outer_scale_denominator"]
            tensors = {}
            for pattern in patterns:
                if pattern in self.names:
                    whole = pattern.endswith("_denominator")
                    tensors[pattern] = self.rows(pattern, 0, 1) if whole else self.rows(pattern, index, 1)
            out = Inkling2LoopDequantizeExperts().convert(
                tensors, patterns, ["x"], model=AsFloat32(), full_layer_name="x")["x"]
            if interleave:
                out = Interleave(dim=1).convert({"x": out}, ["x"], ["x"])["x"]
            assert out.dtype == torch.float32
            decoded.append(out[0])
        self.reads += 1
        self.held[key] = tuple(decoded)
        if len(self.held) > HELD:
            self.held.popitem(last=False)
        return self.held[key]


class PagedExperts(nn.Module):
    """`Inkling2LoopExperts` with each expert's weights read when it is hit."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.act_fn = reference.Inkling2LoopSoftcappedSwiGLU(config)
        # Unregistered, so nothing is loaded into them; the reference's
        # initializer writes to them.
        self.gate_up_proj = torch.empty(0)
        self.down_proj = torch.empty(0)
        self.source = None
        self.layer = None

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            gate_up_proj, down_proj = self.source.expert(self.layer, int(expert_idx))
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            current_hidden_states = self._apply_gate(F.linear(current_state, gate_up_proj))
            current_hidden_states = F.linear(current_hidden_states, down_proj)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states.to(hidden_states.dtype)

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate, up)


def row(scores):
    top = scores.topk(TOP)
    return {
        "top_ids": top.indices.tolist(),
        "top_scores": [float(v) for v in top.values],
        "sampled": [float(scores[i]) for i in SAMPLED],
    }


def main():
    directory, out = Path(sys.argv[1]), Path(sys.argv[2])
    torch.set_num_threads(8)
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    (weight_file,) = set(index["weight_map"].values())
    reference.Inkling2LoopExperts = PagedExperts
    started = time.time()
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        directory, dtype=torch.float32).eval()
    source = Source(directory / weight_file)
    layers = 0
    for name, module in model.named_modules():
        if isinstance(module, PagedExperts):
            module.source = source
            module.layer = int(name.split("layers.")[1].split(".")[0])
            layers += 1
    assert layers == model.config.text_config.num_hidden_layers
    assert all(p.dtype == torch.float32 for p in model.parameters())
    print("loaded in %.0f s" % (time.time() - started), flush=True)

    margins = []

    def routing(module, _inputs, outputs):
        scores = torch.sigmoid(outputs[0]) + module.e_score_correction_bias
        ranked = scores.sort(dim=-1, descending=True).values
        margins.append((ranked[:, module.top_k - 1] - ranked[:, module.top_k]).min().item())

    for module in model.modules():
        if type(module).__name__ == "Inkling2LoopTopKRouter":
            module.register_forward_hook(routing)

    tokenizer = AutoTokenizer.from_pretrained(directory)
    prompts = [(text, tokenizer(text, add_special_tokens=False)["input_ids"]) for text in TEXTS]
    chat = tokenizer.apply_chat_template(CHAT, tokenize=True, add_generation_prompt=True, return_dict=True)
    prompts.append((tokenizer.decode(chat["input_ids"]), list(chat["input_ids"])))

    cases = []
    for text, ids in prompts:
        started = time.time()
        margins.clear()
        with torch.no_grad():
            step = model(input_ids=torch.tensor([ids]), use_cache=True)
            prompt_rows = [row(scores) for scores in step.logits[0]]
            cache, continuation, steps, choice = step.cache, [], [], []
            for _ in range(CONTINUATION):
                top = step.logits[0, -1].topk(2)
                choice.append(float(top.values[0] - top.values[1]))
                continuation.append(int(top.indices[0]))
                step = model(input_ids=top.indices[:1].reshape(1, 1), cache=cache, use_cache=True)
                cache = step.cache
                steps.append(row(step.logits[0, -1]))
        cases.append({
            "text": text,
            "ids": ids,
            "prompt": prompt_rows,
            "continuation": continuation,
            "continuation_text": tokenizer.decode(continuation),
            "steps": steps,
            "routing_margin": min(margins),
            "choice_margin": min(choice),
        })
        print(len(ids), "tokens ->", repr(cases[-1]["continuation_text"]),
              "routing margin %.1e" % min(margins), "choice margin %.1e" % min(choice),
              "%.0f s" % (time.time() - started), "expert reads", source.reads, flush=True)

    result = {
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "dtype": "float32",
        "sampled_columns": SAMPLED,
        "cases": cases,
    }
    out.write_text(json.dumps(result, ensure_ascii=True) + "\n", encoding="utf-8")


main()
