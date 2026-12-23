import sys
from pathlib import Path

import gguf
import librosa
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoProcessor, ParakeetForTDT

from reference_parakeet_tiny import greedy


def double_features(extractor, wave):
    single = extractor._torch_extract_fbank_features
    extractor.mel_filters = extractor.mel_filters.double()
    extractor._torch_extract_fbank_features = lambda wave, device: single(wave.double(), device)
    torch.set_default_dtype(torch.float64)
    try:
        extracted = extractor(wave, sampling_rate=16_000, return_tensors="pt")
    finally:
        torch.set_default_dtype(torch.float32)
        extractor._torch_extract_fbank_features = single
    extracted["input_features"] = extracted["input_features"].float()
    return extracted


def reference(model, processor, audio):
    wave, _ = librosa.load(audio, sr=16_000, mono=True)
    extracted = double_features(processor.feature_extractor, wave)
    valid = int(extracted["attention_mask"].sum())
    io = {"waveform": torch.from_numpy(wave), "features": extracted["input_features"][0, :valid]}
    hooks = {"subsampling": model.encoder.subsampling}
    hooks |= {f"layer{i}": layer for i, layer in enumerate(model.encoder.layers)}
    handles = [
        module.register_forward_hook(
            lambda _module, _inputs, output, name=name: io.__setitem__(
                name, output[0] if isinstance(output, tuple) else output
            )
        )
        for name, module in hooks.items()
    ]
    with torch.no_grad():
        encoded = model.encoder(**extracted)
        frames = int(encoded.attention_mask.sum())
        for handle in handles:
            handle.remove()
        projected = model.encoder_projector(encoded.last_hidden_state)[:, :frames]
        generated = model.generate(**extracted, return_dict_in_generate=True)
        emissions = greedy(
            model, projected, model.config.blank_token_id, model.config.max_symbols_per_step
        )
    width = model.config.encoder_config.hidden_size
    for name in hooks:
        io[name] = io[name].reshape(1, -1, width)[:, :frames]
    io["projected"] = projected
    io["emissions"] = torch.tensor(emissions)
    text = processor.batch_decode(generated.sequences, skip_special_tokens=True)[0]
    return {name: value.contiguous().float() for name, value in io.items()}, text


NAMES = [
    ("encoder.pre_encode.conv.", "encoder.subsampling.layers."),
    ("encoder.pre_encode.out.", "encoder.subsampling.linear."),
    ("decoder.prediction.embed.", "decoder.embedding."),
    ("joint.enc.", "encoder_projector."),
    ("joint.pred.", "decoder.decoder_projector."),
    ("joint.joint_net.2.", "joint.head."),
    (".self_attn.linear_q.", ".self_attn.q_proj."),
    (".self_attn.linear_k.", ".self_attn.k_proj."),
    (".self_attn.linear_v.", ".self_attn.v_proj."),
    (".self_attn.linear_out.", ".self_attn.o_proj."),
    (".self_attn.linear_pos.", ".self_attn.relative_k_proj."),
    (".self_attn.pos_bias_", ".self_attn.bias_"),
    (".conv.batch_norm.", ".conv.norm."),
]


def read_gguf(path, model):
    state = model.state_dict()
    unread = {name for name in state if not name.endswith("num_batches_tracked")}
    for tensor in gguf.GGUFReader(path).tensors:
        name = tensor.name
        for stored, read in NAMES:
            name = name.replace(stored, read)
        if ".dec_rnn.lstm." in name:
            gate, kind = name.split(".")[-2:]
            name = f"decoder.lstm.{kind}_{gate}"
        if name not in state:
            print("not a weight:", tensor.name)
            continue
        values = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        state[name].copy_(torch.from_numpy(np.array(values)).reshape(state[name].shape))
        unread.remove(name)
    assert not unread, unread


def main():
    directory = Path(sys.argv[1])
    model = ParakeetForTDT.from_pretrained(directory, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(directory)
    for precision in ("f32", "q8"):
        if precision == "q8":
            read_gguf(directory / "parakeet-tdt-0.6b-v3.q8_0.gguf", model)
        for audio in map(Path, sys.argv[2:]):
            tensors, text = reference(model, processor, audio)
            out = directory / f"{audio.stem}.{precision}.safetensors"
            save_file(tensors, out, {"text": text})
            print(f"{out.name}: {len(tensors['emissions'])} tokens\n{text}")


if __name__ == "__main__":
    main()
