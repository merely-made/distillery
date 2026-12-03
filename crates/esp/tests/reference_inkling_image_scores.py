# Copyright 2026 Mark Alan Boykin
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""The published Inkling 2 Mini checkpoint run by the reference on prompts
with images (inkling-body P4, D15, D28), in float32 on the CPU.

The model is run as `reference_inkling_scores.py` runs it (the reference's
expert module replaced by one that reads each expert from the file; nothing
else changed), and the reference's own processor makes the prompt: the
checkpoint's chat template with the generation prompt, and the reference
image processor, which expands each placeholder to its image's tokens.

The images are drawn here by formulas (no files, no randomness beyond a fixed
integer hash) and stored in the fixture as hex bytes, so Rust rebuilds them
exactly. `VARIANT` changes the picture's content, never the model.

    python -I reference_inkling_image_scores.py MODEL_DIR OUTPUT_JSON [VARIANT]

Made with torch 2.15.0, transformers 5.25.1, torchvision 0.29.2, pillow 13.0.0.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
import transformers.models.inkling2_loop.modeling_inkling2_loop as reference
from PIL import Image
from transformers import AutoTokenizer
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
from transformers.models.inkling2.processing_inkling2 import Inkling2Processor

# The text script's expert paging and row recording, taken from its source
# without running its `main`.
_text_script = Path(__file__).with_name("reference_inkling_scores.py")
_names = {"__file__": str(_text_script)}
exec(compile(_text_script.read_text(encoding="utf-8").rsplit("\nmain()", 1)[0], str(_text_script), "exec"), _names)
Source, PagedExperts, row = _names["Source"], _names["PagedExperts"], _names["row"]
SAMPLED, CONTINUATION = _names["SAMPLED"], _names["CONTINUATION"]


def checker(h, w, period):
    y, x = np.mgrid[0:h, 0:w]
    return ((y // period + x // period) % 2).astype(np.int64)


def picture(kind, h, w, variant):
    """Smooth gradients, a disc, a bar and text-like blocks; integer maths."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    r = (x * 255 // max(w - 1, 1) + 37 * variant) % 256
    g = (y * 255 // max(h - 1, 1) + 91 * variant) % 256
    b = ((x + y) * 255 // max(h + w - 2, 1)) % 256
    pixels = np.stack([r, g, b], axis=-1)
    cy, cx, rad = h * (3 + variant % 3) // 8, w * (2 + variant % 4) // 8, min(h, w) // 4
    disc = (y - cy) ** 2 + (x - cx) ** 2 <= rad * rad
    pixels[disc] = (255 - 60 * (variant % 3), 40 + 50 * (variant % 4), 30)
    bar = (y >= h * 3 // 4) & (y < h * 7 // 8)
    pixels[bar] = (20 + 30 * (variant % 5), 20, 160)
    # Text-like blocks: short dark strokes of varying length on a light band.
    band = (y >= h // 8) & (y < h // 8 + max(h // 6, 3))
    pixels[band] = 235
    for line in range(3):
        top = h // 8 + 1 + line * max(h // 20, 1) * 2
        left = w // 16
        for word in range(6):
            length = max(w // 20, 2) * (2 + (word * 5 + line * 3 + variant) % 4)
            right = min(left + length, w - 1)
            pixels[top:top + max(h // 40, 1), left:right] = 25
            left = right + max(w // 40, 2)
    if kind == "rgba":
        # Fully opaque, fully clear and everything between: a diagonal ramp,
        # with a clear corner and an opaque disc.
        alpha = ((x * 2 + y * 3) * 255 // (2 * w + 3 * h)).astype(np.int64)
        alpha[:h // 5, :w // 5] = 0
        alpha[disc] = 255
        pixels = np.concatenate([pixels, alpha[..., None]], axis=-1)
    return pixels.astype(np.uint8)


# (name, question, [(format, height, width)]). Blocks are 40 pixels: 120x160
# is 3 by 4 tokens, 70x95 is 2 by 3 (padded on both sides), 80x80 and 40x120
# are 2 by 2 and 1 by 3.
CASES = [
    ("rgb 3x4 tokens", "What does this picture show?", [("rgb", 120, 160)]),
    ("rgba 2x3 tokens, padded", "Describe the shapes in this image.", [("rgba", 70, 95)]),
    ("two images", "Which of these two is wider?", [("rgb", 80, 80), ("rgb", 40, 120)]),
]


def main():
    directory, out = Path(sys.argv[1]), Path(sys.argv[2])
    variant = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    torch.set_num_threads(8)
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    (weight_file,) = set(index["weight_map"].values())
    reference.Inkling2LoopExperts = PagedExperts
    started = time.time()
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        directory, dtype=torch.float32).eval()
    source = Source(directory / weight_file)
    for name, module in model.named_modules():
        if isinstance(module, PagedExperts):
            module.source = source
            module.layer = int(name.split("layers.")[1].split(".")[0])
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
    template = (directory / "chat_template.jinja").read_text(encoding="utf-8")
    processor = Inkling2Processor(image_processor=Inkling2ImageProcessor(), tokenizer=tokenizer,
                                  chat_template=template)
    assert processor.image_token_id == model.config.image_token_id, (
        processor.image_token_id, model.config.image_token_id)

    cases = []
    for name, question, shapes in CASES:
        arrays = [picture(kind, h, w, variant + n) for n, (kind, h, w) in enumerate(shapes)]
        pictures = [Image.fromarray(a, "RGBA" if a.shape[2] == 4 else "RGB") for a in arrays]
        content = [{"type": "image", "image": p} for p in pictures] + [{"type": "text", "text": question}]
        batch = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt")
        ids = batch["input_ids"][0].tolist()
        grid = batch["image_grid_thw"]
        assert len(ids) <= 150, len(ids)
        started = time.time()
        margins.clear()
        with torch.no_grad():
            step = model(input_ids=batch["input_ids"], pixel_values=batch["pixel_values"],
                         image_grid_thw=grid, use_cache=True)
            prompt_rows = [row(scores) for scores in step.logits[0]]
            cache, continuation, steps, choice = step.cache, [], [], []
            for _ in range(CONTINUATION):
                top = step.logits[0, -1].topk(2)
                choice.append(float(top.values[0] - top.values[1]))
                continuation.append(int(top.indices[0]))
                step = model(input_ids=top.indices[:1].reshape(1, 1), cache=cache, use_cache=True)
                cache = step.cache
                steps.append(row(step.logits[0, -1]))
        images = [
            {"format": "rgba" if a.shape[2] == 4 else "rgb", "height": a.shape[0], "width": a.shape[1],
             "hex": a.reshape(-1).tobytes().hex()}
            for a in arrays
        ]
        cases.append({
            "name": name,
            "text": tokenizer.decode(ids),
            "ids": ids,
            "images": images,
            "grid": grid.tolist(),
            "prompt": prompt_rows,
            "continuation": continuation,
            "continuation_text": tokenizer.decode(continuation),
            "steps": steps,
            "routing_margin": min(margins),
            "choice_margin": min(choice),
        })
        print(name, len(ids), "tokens", grid.tolist(), "->", repr(cases[-1]["continuation_text"]),
              "routing margin %.1e" % min(margins), "choice margin %.1e" % min(choice),
              "%.0f s" % (time.time() - started), "expert reads", source.reads, flush=True)

    result = {
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "torchvision": __import__("torchvision").__version__,
        },
        "dtype": "float32",
        "image_token_id": processor.image_token_id,
        "variant": variant,
        "sampled_columns": SAMPLED,
        "cases": cases,
    }
    out.write_text(json.dumps(result, ensure_ascii=True) + "\n", encoding="utf-8")


main()
