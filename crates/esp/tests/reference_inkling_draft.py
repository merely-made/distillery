# Copyright 2026 Mark Alan Boykin
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""Inkling 2's prediction head (`mtp.safetensors`, a DSpark drafter) as plain
float32 PyTorch on the CPU (inkling-body P5, D38, F27), fed the main model's
captured states from the transformers reference.

Transcribed from vLLM at commit eca2dfecd0621212c0fe37ea9954e42143ef2758
(Apache-2.0): `vllm/models/inkling2/nvidia/dspark.py`, `nvidia/ops/dspark.py`
(`mix_rmsnorm`, `qk_norm_rope_`, `rope_`, `silu_and_mul`, `add_softcap`,
`markov_gate`), `speculator.py`, `configs.py` (`Inkling2DSparkConfig`),
`nvidia/loop.py` lines 335 to 411 (which states are captured), and
`v1/worker/gpu/spec_decode/dflash/speculator.py` (block layout). No vllm
import and no Triton; every operation is float32 with no bf16 rounding in
between, so vLLM's rounding to match its bf16 reference is not reproduced.
The `hidden_out` fold into the output embedding is done in float64, as vLLM
does, then kept in float32.

Two modes:

    python -I reference_inkling_draft.py tiny fixtures/inkling_tiny
        adds `mtp_config` to config.json, writes mtp.safetensors (random,
        exact in bf16) and reference_draft.json. The other files are read only.
    python -I reference_inkling_draft.py published MODEL_DIR OUTPUT_JSON
        the published checkpoint, experts paged from the file as in
        reference_inkling_scores.py, on that script's prompts.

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
from safetensors.torch import load_file, save_file
from torch import nn

CHOICE_MARGIN = 2e-2
GAIN = 0.7
MARKOV_GAIN = 2.0
TINY_READS = [1, 5, 20, 39]
TINY_MTP = {
    "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 8, "intermediate_size": 64, "max_position_embeddings": 4096, "q_bias": False,
    "o_bias": False, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "local_layer_ids": [0, 2],
    "sliding_window_size": 16, "block_size": 8, "markov_rank": 8, "markov_head_type": "rnn_hidden",
    "target_layer_ids": [5, 23, 41, 48],
}


def rms(x, weight, eps):
    """`_RMSNorm` (FlashInfer `rmsnorm`): weight times x / rms, no 1 + weight."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def rope(x, positions, theta):
    """Neox RoPE on `(T, heads, D)`: halves, not interleaved pairs. Angles in
    float64 (vLLM builds its table in float32)."""
    half = x.shape[-1] // 2
    inv = 1.0 / theta ** (torch.arange(0, 2 * half, 2, dtype=torch.float64) / (2 * half))
    angles = positions.to(torch.float64)[:, None] * inv[None]
    cos, sin = angles.cos().float()[:, None], angles.sin().float()[:, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Draft:
    """The drafter's forward pass and Markov head for one request."""

    def __init__(self, config, weights, embed, lm_head, softcap, vocab):
        self.c = config
        self.w = {k: v.float() for k, v in weights.items()}
        self.embed = embed  # ids -> embed_norm(embed_tokens(ids)), the main model's
        self.lm_head = lm_head.float()  # (vocab, hidden), the main model's unembed
        self.softcap = softcap
        self.vocab = vocab
        # `refresh_derived_weights`: softmax of fuse_weight rows in f32.
        self.alpha = torch.softmax(self.w["fuse_weight"], dim=-1)
        # `Inkling2MarkovHead.fold`: hidden_out into the LM head rows in f64.
        projection = self.w["markov_head.hidden_out.weight"].double()
        bias = self.w["markov_head.hidden_out.bias"].double()
        rows = self.lm_head.shape[0]
        self.fold_weight = torch.empty(rows, projection.shape[1])
        self.fold_bias = torch.empty(rows)
        for start in range(0, rows, 4096):
            head = self.lm_head[start:start + 4096].double()
            self.fold_weight[start:start + 4096] = (head @ projection).float()
            self.fold_bias[start:start + 4096] = (head @ bias).float()

    def mix(self, features, row, norm):
        """`mix_rmsnorm`: the alpha-weighted sum of the four states, normed."""
        mixed = (features * self.alpha[row][None, :, None]).sum(1)
        return rms(mixed, self.w[norm], self.c["rms_norm_eps"])

    def attention(self, i, h, ctx, n):
        c, w, eps = self.c, self.w, self.c["rms_norm_eps"]
        p = f"layers.{i}.self_attn."
        heads, kv_heads, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        theta = c["rope_theta"]
        block = h.shape[0]
        # `store_context_kv`: keys normed per head with k_norm_ctx, rotated at
        # their own positions; values raw.
        k_ctx = (ctx @ w[p + "k_proj_ctx.weight"].T).view(-1, kv_heads, dim)
        k_ctx = rope(rms(k_ctx, w[p + "k_norm_ctx.weight"], eps), torch.arange(n), theta)
        v_ctx = (ctx @ w[p + "v_proj_ctx.weight"].T).view(-1, kv_heads, dim)
        # `qk_norm_rope_` on the block's q and k at positions n .. n + block - 1.
        positions = torch.arange(n, n + block)
        q = rope(rms((h @ w[p + "q_proj.weight"].T).view(block, heads, dim), w[p + "q_norm.weight"], eps),
                 positions, theta)
        k = rope(rms((h @ w[p + "k_proj.weight"].T).view(block, kv_heads, dim), w[p + "k_norm.weight"], eps),
                 positions, theta)
        v = (h @ w[p + "v_proj.weight"].T).view(block, kv_heads, dim)
        # Local layers see the last sliding_window_size positions before the
        # block, the others all of them; every query sees the whole block.
        start = max(0, n - c["sliding_window_size"]) if i in c["local_layer_ids"] else 0
        keys = torch.cat([k_ctx[start:], k]).repeat_interleave(heads // kv_heads, 1)
        values = torch.cat([v_ctx[start:], v]).repeat_interleave(heads // kv_heads, 1)
        scores = torch.einsum("qhd,khd->hqk", q, keys) * dim ** -0.5
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values).reshape(block, heads * dim)
        return out @ w[p + "o_proj.weight"].T

    def block(self, features, anchor):
        """`Inkling2DSparkDecoder.forward` for the block after `n` read tokens;
        returns the final-normed hidden of all block positions."""
        c, w, eps = self.c, self.w, self.c["rms_norm_eps"]
        n = features.shape[0]
        size = c["block_size"]
        x = torch.cat([self.embed(torch.tensor([anchor])).float(),
                       w["mask_embed"][None].expand(size - 1, -1)])
        residual = None
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            ctx = self.mix(features, i, p + "dflare_norm.weight")
            # `Inkling2DraftLayer.forward` with `_RMSNorm`'s fused add: the
            # residual takes the unnormed sum, the layer reads its norm.
            if residual is None:
                residual = x
            else:
                residual = residual + x
            h = rms(residual, w[p + "input_layernorm.weight"], eps)
            residual = residual + self.attention(i, h, ctx, n)
            h = rms(residual, w[p + "post_attention_layernorm.weight"], eps)
            gate = h @ w[p + "mlp.gate_proj.weight"].T
            up = h @ w[p + "mlp.up_proj.weight"].T
            x = (F.silu(gate) * up) @ w[p + "mlp.down_proj.weight"].T
        return rms(residual + x, w["norm.weight"], eps)

    def draft(self, features, anchor):
        """Block forward, base logits, then the greedy Markov chain
        (`_sample_sequential` with `markov_argmax`)."""
        w, rank = self.w, self.c["markov_rank"]
        hidden = self.block(features, anchor)[1:]  # the masks, AT the positions they predict
        base = (hidden @ self.lm_head.T)[:, :self.vocab]
        # f_rnn: row -1 of the mix for the last read token (`compute_f_rnn`).
        f_rnn = self.mix(features[-1:], -1, "markov_head.dflare_norm.weight")
        weight, bias = w["markov_head.rnn_proj.weight"], w["markov_head.rnn_proj.bias"]
        # `context`: the [hidden, f_rnn] columns and the bias, all steps at once.
        context = torch.cat([hidden, f_rnn.expand_as(hidden)], -1) @ weight[:, 2 * rank:].T + bias
        state, prev = torch.zeros(rank), anchor
        out = {"hidden": hidden, "base_logits": base, "logits": [], "states": [], "drafts": [], "margins": []}
        for step in range(hidden.shape[0]):
            # `step`: [state, markov_w1[prev]] columns, then `markov_gate`.
            inputs = torch.cat([state, w["markov_head.markov_w1.weight"][prev]])
            raw = context[step] + weight[:, :2 * rank] @ inputs
            gate, cand, latent = raw.chunk(3)
            gate = torch.sigmoid(gate)
            state = gate * state + (1.0 - gate) * torch.tanh(cand)
            markov = self.fold_bias + self.fold_weight @ torch.tanh(latent)
            # `add_softcap`, then the cut to vocab_size (`markov_logits`).
            logits = self.softcap * torch.tanh((base[step] + markov[:self.vocab]) / self.softcap)
            top = logits.topk(2)
            prev = int(top.indices[0])
            out["logits"].append(logits)
            out["states"].append(state)
            out["drafts"].append(prev)
            out["margins"].append(float(top.values[0] - top.values[1]))
        return out


class Capture:
    """The four states vLLM's `Inkling2LoopModel.forward` hands the drafter.

    vLLM appends `stack[num_blocks]` before visit v for v in
    target_layer_ids[:-1], counting (layer, pass) visits in execution order:
    the prelude, each loop pass of the core, then the coda (loop.py 353 to
    387). `stack[num_blocks]` is the running partial block, which
    `_run_layer` takes as the layer's `partial` (its residual, or at a
    boundary the block it closes). In transformers that is the
    `hidden_states` argument of each decoder layer call
    (`block_residual`), and `Inkling2LoopTextModel.forward` calls the layers
    in the same visit order, with each pass restarting from the prelude's
    state before its first call, as vLLM restarts before its capture. The
    last id, num_layer_visits, is vLLM's `out`: the final AttnRes mix
    through `self.norm`, transformers' `language_model.norm` output.
    """

    def __init__(self, model, ids):
        text = model.model.language_model
        self.ids = ids
        self.visit = 0
        self.on = False
        self.states = {}
        for layer in text.layers:
            layer.register_forward_pre_hook(self.before_layer)
        text.norm.register_forward_hook(self.after_norm)
        self.visits = text.config.num_hidden_layers + (text.config.loop_num_passes - 1) * (
            text.config.loop_layer_index_end - text.config.loop_layer_index_start)
        assert ids[-1] == self.visits, (ids, self.visits)

    def before_layer(self, _module, args):
        if self.on and self.visit in self.ids[:-1]:
            self.states[self.visit] = args[0][0].detach().float().clone()
        self.visit += 1

    def after_norm(self, _module, _args, output):
        if self.on:
            self.states[self.ids[-1]] = output[0].detach().float().clone()

    def run(self, call):
        """Features `(tokens, 4, hidden)` of one forward pass."""
        self.visit, self.on, self.states = 0, True, {}
        try:
            result = call()
        finally:
            self.on = False
        assert self.visit == self.visits, self.visit
        return result, torch.stack([self.states[i] for i in self.ids], dim=1)


def tiny_weights(config, padded_vocab, seed):
    """Random weights under the published names, scaled to the small sizes;
    every value exact in bf16."""
    h, heads, kv, dim = config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
    inter, rank, layers = config["intermediate_size"], config["markov_rank"], config["num_hidden_layers"]
    shapes = {"fuse_weight": [layers + 1, len(config["target_layer_ids"])]}
    for i in range(layers):
        p = f"layers.{i}."
        for norm in ("dflare_norm", "input_layernorm", "post_attention_layernorm"):
            shapes[p + norm + ".weight"] = [h]
        shapes |= {p + "mlp.down_proj.weight": [h, inter], p + "mlp.gate_proj.weight": [inter, h],
                   p + "mlp.up_proj.weight": [inter, h], p + "self_attn.k_norm.weight": [dim],
                   p + "self_attn.k_norm_ctx.weight": [dim], p + "self_attn.k_proj.weight": [kv * dim, h],
                   p + "self_attn.k_proj_ctx.weight": [kv * dim, h], p + "self_attn.o_proj.weight": [h, heads * dim],
                   p + "self_attn.q_norm.weight": [dim], p + "self_attn.q_proj.weight": [heads * dim, h],
                   p + "self_attn.v_proj.weight": [kv * dim, h], p + "self_attn.v_proj_ctx.weight": [kv * dim, h]}
    shapes |= {"markov_head.dflare_norm.weight": [h], "markov_head.hidden_out.bias": [h],
               "markov_head.hidden_out.weight": [h, rank], "markov_head.markov_w1.weight": [padded_vocab, rank],
               "markov_head.rnn_proj.bias": [3 * rank], "markov_head.rnn_proj.weight": [3 * rank, 2 * rank + 2 * h],
               "mask_embed": [h], "norm.weight": [h]}
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, shape in sorted(shapes.items()):
        noise = torch.randn(shape, generator=generator)
        if "norm" in name:
            value = 1.0 + 0.3 * noise
        elif name in ("fuse_weight", "mask_embed"):
            value = noise
        elif name == "markov_head.markov_w1.weight":
            # Larger, so the previous token moves the chain.
            value = MARKOV_GAIN * noise
        elif name == "markov_head.hidden_out.weight":
            value = MARKOV_GAIN * GAIN * noise / shape[-1] ** 0.5
        elif name.endswith(".bias"):
            value = 0.3 * noise
        else:
            value = GAIN * noise / shape[-1] ** 0.5
        weights[name] = value.to(torch.bfloat16).contiguous()
    return weights


def floats(tensor):
    return [float(v) for v in tensor.reshape(-1)] if tensor.dim() == 1 else [floats(r) for r in tensor]


def tiny(out):
    torch.set_num_threads(4)
    config_text = (out / "config.json").read_text(encoding="utf-8")
    published = json.loads(config_text)
    if "mtp_config" in published:
        assert published["mtp_config"] == TINY_MTP, "config.json holds a different mtp_config"
    else:
        # Rewriting with the new key appended changes nothing else.
        assert json.dumps(published, indent=2) + "\n" == config_text
    old = json.loads((out / "reference.json").read_text(encoding="utf-8"))
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(out, dtype=torch.float32).eval()
    text = model.config.text_config
    capture = Capture(model, TINY_MTP["target_layer_ids"])
    prompt = old["prompt"]
    with torch.no_grad():
        result, features = capture.run(lambda: model(input_ids=torch.tensor([prompt])))
    # The harness reproduces the existing fixture's logits.
    against = (result.logits[0] - torch.tensor(old["prompt_logits"])).abs().max().item()
    print("prompt logits against reference.json %.1e" % against, flush=True)
    assert against < 1e-5
    embed = model.model.language_model.embed_tokens
    softcap, vocab = text.final_logit_softcapping, text.unpadded_vocab_size
    assert model.lm_head.weight.shape[0] == vocab
    for seed in range(9100, 9300):
        weights = tiny_weights(TINY_MTP, text.vocab_size, seed)
        draft = Draft(TINY_MTP, weights, embed, model.lm_head.weight.detach(), softcap, vocab)
        with torch.no_grad():
            cases = [(n, draft.draft(features[:n], prompt[n])) for n in TINY_READS]
        margin = min(min(c["margins"]) for _, c in cases)
        moving = sum(len(set(c["drafts"])) > 1 for _, c in cases)
        print("seed", seed, "choice margin %.1e" % margin, "chains that change token", moving, flush=True)
        if margin >= CHOICE_MARGIN and moving >= 2:
            break
    else:
        raise SystemExit("no seed clears the margin")
    save_file(weights, out / "mtp.safetensors", metadata={"format": "pt"})
    assert all(torch.equal(load_file(out / "mtp.safetensors")[k], v) for k, v in weights.items())
    if "mtp_config" not in published:
        published["mtp_config"] = TINY_MTP
        (out / "config.json").write_text(json.dumps(published, indent=2) + "\n", encoding="utf-8")
    result = {
        "prompt": prompt,
        "vocab": vocab,
        "features": floats(features),
        "cases": [{
            "read": n,
            "anchor": prompt[n],
            "hidden": floats(c["hidden"]),
            "base_logits": floats(c["base_logits"]),
            "logits": floats(torch.stack(c["logits"])),
            "states": floats(torch.stack(c["states"])),
            "drafts": c["drafts"],
            "choice_margin": min(c["margins"]),
        } for n, c in cases],
        "seed": seed,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    (out / "reference_draft.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    for n, c in cases:
        print("read", n, "anchor", prompt[n], "drafts", c["drafts"], "margin %.2e" % min(c["margins"]))


# The published checkpoint, experts paged from the file
# (from reference_inkling_scores.py).

HELD = 48
TOP = 5
SAMPLED = [0, 1, 2, 17, 198, 1000, 4096, 31337, 65535, 100000, 150000, 199999, 200005, 200006, 200057]
STATE_COLUMNS = [0, 1, 2, 17, 100, 1000, 1151, 2000, 2303]
DRAFTS = 7
TEXTS = [
    "The capital of France is",
    "fn main() {\n    let total: u32 = (1..=10).sum();\n    println!(\"{}\", total);\n}\n",
    "In 1969, Apollo 11 landed on the Moon. The first person to walk on its surface was",
]
CHAT = [{"role": "user", "content": "Name the largest planet in the solar system."}]
TYPES = {"U8": torch.uint8, "F32": torch.float32, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn}


class AsFloat32:
    def get_parameter(self, _name):
        return torch.empty(0, dtype=torch.float32)


class Source:
    """Byte ranges of the weight file, read without mapping all of it."""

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
        info = self.tensors[name]
        dtype, shape = TYPES[info["dtype"]], info["shape"]
        begin, end = info["data_offsets"]
        size = (end - begin) // shape[0]
        self.file.seek(self.start + begin + first * size)
        data = bytearray(self.file.read(count * size))
        return torch.frombuffer(data, dtype=dtype).reshape(count, *shape[1:])

    def expert(self, layer, index):
        from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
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
            gate, up = F.linear(hidden_states[token_idx], gate_up_proj).chunk(2, dim=-1)
            current = F.linear(self.act_fn(gate, up), down_proj) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
        return final_hidden_states.to(hidden_states.dtype)


def row(scores):
    top = scores.topk(TOP)
    return {"top_ids": top.indices.tolist(), "top_scores": [float(v) for v in top.values],
            "sampled": [float(scores[i]) for i in SAMPLED]}


def published(directory, out):
    from transformers import AutoTokenizer
    torch.set_num_threads(8)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    mtp = config["mtp_config"]
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    (weight_file,) = set(index["weight_map"].values())
    reference.Inkling2LoopExperts = PagedExperts
    started = time.time()
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(directory, dtype=torch.float32).eval()
    source = Source(directory / weight_file)
    for name, module in model.named_modules():
        if isinstance(module, PagedExperts):
            module.source = source
            module.layer = int(name.split("layers.")[1].split(".")[0])
    text = model.config.text_config
    vocab = text.unpadded_vocab_size
    assert model.lm_head.weight.shape[0] == vocab
    capture = Capture(model, mtp["target_layer_ids"])
    weights = load_file(directory / "mtp.safetensors")
    draft = Draft(mtp, weights, model.model.language_model.embed_tokens, model.lm_head.weight.detach(),
                  text.final_logit_softcapping, vocab)
    del weights
    print("loaded in %.0f s" % (time.time() - started), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(directory)
    prompts = [(t, tokenizer(t, add_special_tokens=False)["input_ids"]) for t in TEXTS]
    chat = tokenizer.apply_chat_template(CHAT, tokenize=True, add_generation_prompt=True, return_dict=True)
    prompts.append((tokenizer.decode(chat["input_ids"]), list(chat["input_ids"])))
    cases = []
    for text_in, ids in prompts:
        started = time.time()
        with torch.no_grad():
            step, features = capture.run(lambda: model(input_ids=torch.tensor([ids]), use_cache=True))
            top = step.logits[0, -1].topk(2)
            anchor, anchor_margin = int(top.indices[0]), float(top.values[0] - top.values[1])
            cache, token, main = step.cache, anchor, []
            for _ in range(DRAFTS):
                step = model(input_ids=torch.tensor([[token]]), cache=cache, use_cache=True)
                cache = step.cache
                token = int(step.logits[0, -1].argmax())
                main.append(token)
            result = draft.draft(features, anchor)
        agree = 0
        while agree < DRAFTS and result["drafts"][agree] == main[agree]:
            agree += 1
        cases.append({
            "text": text_in,
            "ids": ids,
            "anchor": anchor,
            "anchor_margin": anchor_margin,
            "drafts": result["drafts"],
            "drafts_text": tokenizer.decode(result["drafts"]),
            "main_continuation": main,
            "main_text": tokenizer.decode(main),
            "leading_agreement": agree,
            "base_logits": [row(r) for r in result["base_logits"]],
            "logits": [row(r) for r in result["logits"]],
            "choice_margins": result["margins"],
            "state_columns": STATE_COLUMNS,
            "last_read_features": [[float(f[c]) for c in STATE_COLUMNS] for f in features[-1]],
        })
        print(len(ids), "tokens; anchor", repr(tokenizer.decode([anchor])), "drafts",
              repr(cases[-1]["drafts_text"]), "main", repr(cases[-1]["main_text"]), "agree", agree,
              "%.0f s" % (time.time() - started), "expert reads", source.reads, flush=True)
    output = {
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "dtype": "float32",
        "vocab": vocab,
        "sampled_columns": SAMPLED,
        "cases": cases,
    }
    out.write_text(json.dumps(output, ensure_ascii=True) + "\n", encoding="utf-8")


def main():
    mode = sys.argv[1]
    if mode == "tiny":
        tiny(Path(sys.argv[2]))
    elif mode == "published":
        published(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("mode is tiny or published")


main()
