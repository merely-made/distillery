# Copyright 2026 Mark Alan Boykin
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""A small random Inkling 2 model built and run by the reference (inkling-body
P2, D15). Writes `fixtures/inkling_tiny/`: the config in the published schema,
the weights under the checkpoint's own names and types, and the reference's
logits for one prompt and its greedy continuation.

The model is 48 layer applications deep and its expert routing is a hard
top-k, so a rounding difference grows about a hundredfold on the way through
and a near tie in the router turns it into a different answer. The weights are
therefore kept mild, and the seed is the first one whose every routing decision
and every greedy choice is clear of a tie by the margins below.

    python -I reference_inkling_tiny.py fixtures/inkling2_mini_config.json fixtures/inkling_tiny

Made with torch 2.15.0, transformers 5.25.1, safetensors 0.8.0.
"""

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

PROMPT = 40
CONTINUATION = 12
GAIN = 0.7
ROUTING_MARGIN = 2e-4
CHOICE_MARGIN = 2e-2


def tiny(real):
    text = dict(real["text_config"])
    text.update(
        hidden_size=32, num_hidden_layers=24, vocab_size=40, unpadded_vocab_size=37,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        swa_num_attention_heads=2, swa_num_key_value_heads=2, swa_head_dim=8,
        sliding_window_size=16, d_rel=4, rel_extent=12, n_routed_experts=4,
        num_experts_per_tok=2, intermediate_size=16, log_scaling_n_floor=8,
        # Low enough that the clips and caps act on some values and not others.
        qk_l2_clip_threshold=2.0, rel_l2_clip_threshold=1.2,
        mlp_gate_softcap=1.0, mlp_up_softcap=1.0, final_logit_softcapping=1.5,
        route_scale=2.0, model_max_length=4096,
    )
    text["loop_config"] = dict(text["loop_config"], gate_rank=4)
    vision = dict(real["vision_config"])
    vision.update(text_hidden_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                  native_patch_size=2, projection_hidden_dim=32, posemb_grid_size=2)
    published = dict(real, eos_token_id=3, text_config=text, vision_config=vision)
    published.pop("mtp_config", None)
    published.pop("quantization_config", None)
    return published


def randomize(model, seed):
    """Every parameter away from its initial value and exact in bf16."""
    generator = torch.Generator().manual_seed(seed)
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    with torch.no_grad():
        for name, tensor in tensors.items():
            if not tensor.is_floating_point():
                continue
            noise = torch.randn(tensor.shape, generator=generator)
            if name.endswith(("norm.weight", ".scale")) or "layernorm" in name:
                value = 1.0 + 0.3 * noise
            elif "conv" in name and "weight_proj" not in name:
                value = 0.5 * noise
            elif name.endswith("e_score_correction_bias"):
                value = 0.2 * noise
            elif tensor.dim() >= 2 and not name.endswith("query"):
                value = GAIN * noise / tensor.shape[-1] ** 0.5
            else:
                value = noise
            tensor.copy_(value.to(torch.bfloat16).to(tensor.dtype))


def main():
    real = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    published = tiny(real)
    config = Inkling2LoopConfig(text_config=published["text_config"],
                                vision_config=published["vision_config"],
                                eos_token_id=published["eos_token_id"])
    model = Inkling2LoopForConditionalGeneration(config).float().eval()
    margins = []

    def routing(module, _inputs, outputs):
        scores = torch.sigmoid(outputs[0]) + module.e_score_correction_bias
        ranked = scores.sort(dim=-1, descending=True).values
        margins.append((ranked[:, module.top_k - 1] - ranked[:, module.top_k]).min().item())

    for module in model.modules():
        if type(module).__name__ == "Inkling2LoopTopKRouter":
            module.register_forward_hook(routing)

    for seed in range(8302, 8402):
        randomize(model, seed)
        margins.clear()
        generator = torch.Generator().manual_seed(seed)
        prompt = torch.randint(0, 37, (1, PROMPT), generator=generator)
        with torch.no_grad():
            whole = model(input_ids=prompt).logits[0]
            step = model(input_ids=prompt, use_cache=True)
            cache, ids, steps, choice = step.cache, prompt, [], []
            for _ in range(CONTINUATION):
                top = step.logits[0, -1].topk(2)
                choice.append((top.values[0] - top.values[1]).item())
                ids = torch.cat([ids, top.indices[:1].reshape(1, 1)], dim=1)
                step = model(input_ids=ids[:, -1:], cache=cache, use_cache=True)
                cache = step.cache
                steps.append(step.logits[0, -1])
            # How far the reference is from itself, cached against whole.
            again = model(input_ids=ids).logits[0]
            difference = (again[PROMPT:] - torch.stack(steps)).abs().max().item()
        print("seed", seed, "routing margin %.1e" % min(margins), "choice margin %.1e" % min(choice),
              "cached against whole %.1e" % difference, flush=True)
        if min(margins) >= ROUTING_MARGIN and min(choice) >= CHOICE_MARGIN and difference < 1e-4:
            break
    else:
        raise SystemExit("no seed clears the margins")

    with tempfile.TemporaryDirectory() as scratch:
        model.save_pretrained(scratch)
        # The names survive the trip through the reference's own loader.
        reloaded = Inkling2LoopForConditionalGeneration.from_pretrained(scratch).float().eval()
        with torch.no_grad():
            assert torch.equal(reloaded(input_ids=prompt).logits[0], whole)
        saved = load_file(Path(scratch) / "model.safetensors")
    # The published checkpoint's types: f32 for the queries and the router
    # bias, bf16 for the rest. Every value is already exact in bf16.
    weights = {}
    for name, tensor in sorted(saved.items()):
        plain = "attn_res." in name or "middle_cycle" in name or name.endswith("mlp.gate.bias")
        cast = tensor.float() if plain else tensor.to(torch.bfloat16)
        assert torch.equal(cast.float(), tensor.float()), name
        weights[name] = cast.contiguous()
    save_file(weights, out / "model.safetensors")
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {name: "model.safetensors" for name in weights}},
                   indent=1) + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(published, indent=2) + "\n", encoding="utf-8")
    reference = {
        "prompt": prompt[0].tolist(),
        "continuation": ids[0, PROMPT:].tolist(),
        "prompt_logits": [[float(v) for v in row] for row in whole],
        "continuation_logits": [[float(v) for v in row] for row in steps],
        "seed": seed,
        "cached_against_whole": difference,
        "routing_margin": min(margins),
        "choice_margin": min(choice),
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
    }
    (out / "reference.json").write_text(json.dumps(reference) + "\n", encoding="utf-8")
    print(len(weights), "tensors;", sum(t.numel() for t in weights.values()), "values;",
          "continuation", reference["continuation"], "cached vs whole", difference)


main()
