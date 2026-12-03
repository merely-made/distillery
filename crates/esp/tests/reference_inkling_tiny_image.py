# Copyright 2026 Mark Alan Boykin
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
"""Images through the reference on the tiny Inkling model (inkling-body P4,
D15, D28). Reads the model `reference_inkling_tiny.py` wrote and leaves its
files alone; writes `fixtures/inkling_tiny/reference_image.json`: two generated
images (an RGB one whose patch grid is larger than the position table and not
square, an RGBA one with partial alpha whose size is not a multiple of the
block), the reference image processor's pixel blocks and grid, the encoder's
merged rows, one prompt with both images placed in it, its logits, and a
greedy continuation.

The tiny config has no `image_token_id`, so the reference is given one (36, the
last real id) and the file records it. The model and its seed are fixed; the
search is over the images' seed until every routing decision and every greedy
choice is clear of a tie by the margins the text fixture uses.

    python -I reference_inkling_tiny_image.py fixtures/inkling_tiny

Made with torch 2.15.0, transformers 5.25.1, torchvision 0.29.2, pillow 13.0.0.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor

IMAGE_TOKEN = 36
CONTINUATION = 12
ROUTING_MARGIN = 2e-4
CHOICE_MARGIN = 2e-2
# (format, height, width); the block is 4 pixels, so these are 3 by 5 and 2 by 3
# image tokens, the second padded on the right and below.
IMAGES = [("rgb", 12, 20), ("rgba", 7, 10)]
# Text ids before the first image, between the images, and after the second.
TEXT = [8, 5, 7]


def picture(kind, height, width, rng):
    channels = 4 if kind == "rgba" else 3
    pixels = rng.randint(0, 256, size=(height, width, channels)).astype(np.uint8)
    if kind == "rgba":
        # Fully clear, fully opaque and partial alpha all occur.
        pixels[0, 0, 3], pixels[0, 1, 3], pixels[0, 2, 3] = 0, 255, 128
    return pixels


def main():
    out = Path(sys.argv[1])
    torch.set_num_threads(4)
    config = Inkling2LoopConfig.from_pretrained(out, image_token_id=IMAGE_TOKEN)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(out, config=config, dtype=torch.float32).eval()
    vision = config.vision_config
    block = vision.patch_size * vision.spatial_merge_size
    processor = Inkling2ImageProcessor(size={"height": block, "width": block})
    margins = []

    def routing(module, _inputs, outputs):
        scores = torch.sigmoid(outputs[0]) + module.e_score_correction_bias
        ranked = scores.sort(dim=-1, descending=True).values
        margins.append((ranked[:, module.top_k - 1] - ranked[:, module.top_k]).min().item())

    for module in model.modules():
        if type(module).__name__ == "Inkling2LoopTopKRouter":
            module.register_forward_hook(routing)

    # The text is fixed; only the images change from seed to seed.
    text_generator = torch.Generator().manual_seed(1)
    text = [torch.randint(0, IMAGE_TOKEN, (n,), generator=text_generator).tolist() for n in TEXT]

    for seed in range(1, 400):
        rng = np.random.RandomState(seed)
        arrays = [picture(kind, h, w, rng) for kind, h, w in IMAGES]
        pictures = [Image.fromarray(a, "RGBA" if a.shape[2] == 4 else "RGB") for a in arrays]
        batch = processor(images=pictures, return_tensors="pt")
        pixels, grid = batch["pixel_values"], batch["image_grid_thw"]
        counts = grid.prod(-1).tolist()
        prompt = text[0] + [IMAGE_TOKEN] * counts[0] + text[1] + [IMAGE_TOKEN] * counts[1] + text[2]
        ids = torch.tensor([prompt])
        margins.clear()
        with torch.no_grad():
            features = model.model.get_image_features(pixels, grid, return_dict=True).pooler_output
            whole = model(input_ids=ids, pixel_values=pixels, image_grid_thw=grid).logits[0]
            step = model(input_ids=ids, pixel_values=pixels, image_grid_thw=grid, use_cache=True)
            cache, all_ids, steps, choice = step.cache, ids, [], []
            for _ in range(CONTINUATION):
                top = step.logits[0, -1].topk(2)
                choice.append((top.values[0] - top.values[1]).item())
                all_ids = torch.cat([all_ids, top.indices[:1].reshape(1, 1)], dim=1)
                step = model(input_ids=all_ids[:, -1:], cache=cache, use_cache=True)
                cache = step.cache
                steps.append(step.logits[0, -1])
            if (all_ids[0, len(prompt):] == IMAGE_TOKEN).any():
                print("seed", seed, "continuation holds the image token", flush=True)
                continue
            again = model(input_ids=all_ids, pixel_values=pixels, image_grid_thw=grid).logits[0]
            difference = (again[len(prompt):] - torch.stack(steps)).abs().max().item()
        print("seed", seed, "routing margin %.1e" % min(margins), "choice margin %.1e" % min(choice),
              "cached against whole %.1e" % difference, flush=True)
        if min(margins) >= ROUTING_MARGIN and min(choice) >= CHOICE_MARGIN and difference < 1e-4:
            break
    else:
        raise SystemExit("no image seed clears the margins")

    images = [
        {"format": kind, "height": h, "width": w, "bytes": a.reshape(-1).tolist()}
        for (kind, h, w), a in zip(IMAGES, arrays)
    ]
    reference = {
        "image_token_id": IMAGE_TOKEN,
        "block": block,
        "images": images,
        "pixel_values": [float(v) for v in pixels.reshape(-1).tolist()],
        "grid": grid.tolist(),
        "image_rows": [[[float(v) for v in row] for row in rows] for rows in features],
        "prompt": prompt,
        "continuation": all_ids[0, len(prompt):].tolist(),
        "prompt_logits": [[float(v) for v in row] for row in whole],
        "continuation_logits": [[float(v) for v in row] for row in steps],
        "seed": seed,
        "cached_against_whole": difference,
        "routing_margin": min(margins),
        "choice_margin": min(choice),
        "versions": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "torchvision": __import__("torchvision").__version__,
        },
    }
    (out / "reference_image.json").write_text(json.dumps(reference) + "\n", encoding="utf-8")
    print("prompt", len(prompt), "tokens;", counts, "image tokens; continuation", reference["continuation"],
          "cached vs whole", difference)


main()
