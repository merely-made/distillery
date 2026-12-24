import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import ParakeetFeatureExtractor, ParakeetForTDT, ParakeetTDTConfig

SEED = 47
SAMPLES = 20_850
TOKENS = [10, 3, 7, 1, 9, 2]
CONFIG = {
    "encoder_config": {
        "hidden_size": 16, "num_attention_heads": 2, "num_key_value_heads": 2,
        "intermediate_size": 32, "num_hidden_layers": 2, "num_mel_bins": 24,
        "subsampling_conv_channels": 4, "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2, "subsampling_factor": 8, "conv_kernel_size": 5,
        "attention_bias": False, "convolution_bias": False, "scale_input": False,
        "max_position_embeddings": 5000, "hidden_act": "silu", "dropout": 0.0,
        "dropout_positions": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
        "layerdrop": 0.0,
    },
    "decoder_hidden_size": 12, "num_decoder_layers": 2, "vocab_size": 11,
    "blank_token_id": 10, "pad_token_id": 2, "durations": [0, 1, 2, 3, 4],
    "hidden_act": "relu", "max_symbols_per_step": 10,
}


def randomize(model, generator):
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    with torch.no_grad():
        for name, tensor in tensors.items():
            if not tensor.is_floating_point() or name.endswith("inv_freq"):
                continue
            noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float64)
            if name.endswith("running_var"):
                value = 0.5 + torch.rand(tensor.shape, generator=generator, dtype=torch.float64)
            elif "norm" in name and name.endswith(".weight"):
                value = 1.0 + 0.2 * noise
            elif name.startswith(("decoder.", "joint.")):
                value = 1.5 * noise
            else:
                fan_in = tensor[0].numel() if tensor.dim() > 1 else 4
                value = noise / fan_in**0.5
            tensor.copy_(value.float())


def waveform(samples):
    t = np.arange(samples, dtype=np.float64)
    wave = 0.3 * np.sin(2 * np.pi * (200.0 + t / 40.0) * t / 16_000.0)
    wave += 0.1 * np.sin(2 * np.pi * 2_500.0 * t / 16_000.0) * (t % 4_000 < 2_000)
    wave += 0.02 * (((t * 7_919) % 1_009) / 504.5 - 1.0)
    return wave.astype(np.float32)


def greedy(model, encoded, blank, max_symbols):
    durations = model.config.durations
    vocab = model.config.vocab_size
    frame, symbols, tokens, out = 0, 0, [blank], []
    while frame < encoded.shape[1]:
        predicted = model.decoder(torch.tensor([tokens]))[:, -1:]
        scores = model.joint(
            encoder_hidden_states=encoded[:, frame : frame + 1], decoder_hidden_states=predicted
        )[0, 0]
        token = int(scores[:vocab].argmax())
        duration = durations[int(scores[vocab:].argmax())]
        advance = duration
        if token == blank:
            advance = max(advance, 1)
        else:
            out.append((token, frame, duration))
            tokens.append(token)
            symbols += 1
            if symbols >= max_symbols:
                advance = max(advance, 1)
        if advance:
            symbols = 0
        frame += advance
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(SEED)
    model = ParakeetForTDT(ParakeetTDTConfig(**CONFIG)).double().eval()
    randomize(model, generator)

    wave = waveform(SAMPLES)
    extracted = ParakeetFeatureExtractor(feature_size=24)(
        wave, sampling_rate=16_000, return_tensors="pt"
    )
    valid = int(extracted["attention_mask"].sum())
    features = extracted["input_features"].double()
    io = {"waveform": torch.from_numpy(wave), "features": features[0, :valid]}

    hooks = {"subsampling": model.encoder.subsampling}
    hooks |= {f"layer{i}": layer for i, layer in enumerate(model.encoder.layers)}
    for name, module in hooks.items():
        module.register_forward_hook(
            lambda _module, _inputs, output, name=name: io.__setitem__(
                name, output[0] if isinstance(output, tuple) else output
            )
        )
    with torch.no_grad():
        encoded = model.encoder(
            input_features=features, attention_mask=extracted["attention_mask"].long()
        )
        frames = int(encoded.attention_mask.sum())
        projected = model.encoder_projector(encoded.last_hidden_state)[:, :frames]
        for name in hooks:
            io[name] = io[name].reshape(1, -1, 16)[:, :frames]
        io["projected"] = projected
        decoded = model.decoder(torch.tensor([TOKENS]))
        io["lattice"] = torch.cat([
            model.joint(
                encoder_hidden_states=projected, decoder_hidden_states=decoded[:, u : u + 1]
            )
            for u in range(len(TOKENS))
        ])
        emissions = greedy(model, projected, CONFIG["blank_token_id"], 10)
        capped = greedy(model, projected, CONFIG["blank_token_id"], 2)
    io["tokens"] = torch.tensor(TOKENS)
    io["emissions"] = torch.tensor(emissions)
    io["capped"] = torch.tensor(capped)

    weights = {name: value.clone() for name, value in model.state_dict().items()}
    save_file(
        {k: v.float().contiguous() if v.is_floating_point() else v for k, v in weights.items()},
        out / "tiny.safetensors",
    )
    save_file(
        {k: v.contiguous().float() for k, v in io.items()}, out / "reference.safetensors"
    )
    config = dict(CONFIG, model_type="parakeet_tdt")
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    print(f"{valid} feature frames, {frames} encoder frames, emissions {emissions}")


if __name__ == "__main__":
    main()
