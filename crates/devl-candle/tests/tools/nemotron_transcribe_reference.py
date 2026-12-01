"""Upstream BF16 parity reference for Nemotron 3.5 Transcribe (docs/ARCHITECTURE.md Section 8).

Extends the Section 8.12 procedure. It loads the pinned checkpoint with the same weight-reading
changes (sequential `pread`, page-cache eviction, CUDA allocator cap; no offload, no quantization),
runs one greedy transcription of the fixture, and additionally records:

- the smallest distance of a speaker probability to the 0.5 activity threshold,
- the parameter dtypes and the attention and experts implementations upstream selected,
- intermediate tensors for the Rust comparison: log-mel features, speaker logits and
  probabilities, ASR encoder output, projected audio embeddings, per-block hidden states of the
  prompt prefill and of every decode step, and the logits of every generated position.

Usage, with the reference venv of Section 8.12 active and `CKPT` the checkpoint directory that
also holds `sample1.flac`:

    python -I nemotron_transcribe_reference.py CKPT --preflight
    HF_DEACTIVATE_ASYNC_LOAD=1 python -I nemotron_transcribe_reference.py CKPT

Writes `CKPT/parity-reference.json`, `CKPT/parity-reference.safetensors`, and `CKPT/sample1.wav`
(the decoded PCM16 fixture, for the Rust test). Nothing is written to the repository.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import transformers
from safetensors.torch import save_file

PCM_SHA256 = "54b27daf4b344789d4eedf99be00f2b861b5f235a110df38a53171c31052850a"
WEIGHTS_SIZE = 67496013734
WEIGHTS_SHA256 = "03142dde5176c1d4df21ee829642745a1d670ea4d79e1a4684c64d53195acff2"

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--preflight", action="store_true")
args = parser.parse_args()
root = args.checkpoint.resolve()

pcm, rate = sf.read(root / "sample1.flac", dtype="int16")
assert rate == 16000 and pcm.ndim == 1
pcm_hash = hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
assert pcm_hash == PCM_SHA256, pcm_hash
processor = transformers.AutoProcessor.from_pretrained(root, local_files_only=True)
inputs = processor.apply_transcription_request([pcm.astype(np.float32) / 32768.0])
assert inputs["input_ids"].shape[-1] == 223
if args.preflight:
    print("Pinned processor and fixture validated; prompt length 223")
    raise SystemExit

wav = root / "sample1.wav"
partial_wav = root / "sample1.wav.partial"
sf.write(partial_wav, pcm, 16000, subtype="PCM_16", format="WAV")
again, _ = sf.read(partial_wav, dtype="int16")
assert np.array_equal(again, pcm)
partial_wav.replace(wav)

assert (root / "model.safetensors").stat().st_size == WEIGHTS_SIZE
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
with Path("/proc/meminfo").open() as meminfo:
    available_kib = next(int(line.split()[1]) for line in meminfo if line.startswith("MemAvailable:"))
if available_kib < 80 * 1024**2:
    raise SystemExit("Reference requires 80 GiB available on the GB10")
from transformers import modeling_utils

weights = root / "model.safetensors"
with weights.open("rb") as f:
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
torch.cuda.set_per_process_memory_fraction(0.68, device=0)
safe_open = modeling_utils.safe_open


def open_checkpoint(filename, *args, **kwargs):
    if Path(filename).resolve() == weights and kwargs.get("backend") == "mmap":
        kwargs["backend"] = "pread"
    return safe_open(filename, *args, **kwargs)


with patch.object(modeling_utils, "safe_open", open_checkpoint):
    model = transformers.AutoModelForMultimodalLM.from_pretrained(
        root, local_files_only=True, dtype=torch.bfloat16, device_map="cuda",
    ).eval()
gc.collect()
torch.cuda.empty_cache()
print("Checkpoint loaded with pread; starting greedy decode", flush=True)

# Parameter dtypes and implementations as loaded.
params = dict(model.named_parameters())
buffers = dict(model.named_buffers())


def dtype_of(name):
    tensor = params.get(name, buffers.get(name))
    return None if tensor is None else str(tensor.dtype)


lm = model.model.language_model
audit = {
    "lm_attn_implementation": lm.config._attn_implementation,
    "lm_experts_implementation": getattr(lm.config, "_experts_implementation", None),
    "audio_attn_implementation": model.model.audio_tower.config._attn_implementation,
    "asr_attn_implementation": model.model.audio_tower.asr_encoder.config._attn_implementation,
    "diarization_attn_implementation": model.model.audio_tower.diarization_model.config._attn_implementation,
    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    "matmul_allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    "dtypes": {
        name: dtype_of(name)
        for name in [
            "model.language_model.embeddings.weight",
            "model.language_model.layers.0.norm.weight",
            "model.language_model.layers.0.mixer.A_log",
            "model.language_model.layers.0.mixer.D",
            "model.language_model.layers.0.mixer.dt_bias",
            "model.language_model.layers.0.mixer.conv1d.weight",
            "model.language_model.layers.0.mixer.norm.weight",
            "model.language_model.layers.1.mixer.gate.weight",
            "model.language_model.layers.1.mixer.gate.e_score_correction_bias",
            "model.language_model.layers.1.mixer.experts.up_proj",
            "model.language_model.layers.5.mixer.q_proj.weight",
            "model.language_model.norm_f.weight",
            "lm_head.weight",
            "model.audio_tower.asr_encoder.layers.0.self_attn.q_proj.weight",
            "model.audio_tower.diarization_model.classifier.out_proj.weight",
            "model.audio_tower.speaker_norm.weight",
            "model.audio_tower.speaker_embedding.weight",
            "model.multi_modal_projector.weight",
        ]
    },
}
print(json.dumps(audit, indent=2), flush=True)

captured = {}


def keep(name):
    def hook(_module, _inputs, output):
        captured.setdefault(name, output)

    return hook


handles = [
    model.model.audio_tower.register_forward_hook(keep("audio_tower")),
    model.model.multi_modal_projector.register_forward_hook(keep("projector")),
]
inputs = inputs.to("cuda")
with torch.inference_mode():
    decoded = model.generate(
        **inputs, do_sample=False, num_beams=1, max_new_tokens=512,
        output_logits=True, output_hidden_states=True, return_dict_in_generate=True,
    )
for handle in handles:
    handle.remove()

prompt_len = inputs["input_ids"].shape[-1]
tokens = decoded.sequences[0, prompt_len:].tolist()
assert tokens and tokens[-1] == 11, f"Expected EOS 11, got {tokens[-1:]}"

audio = captured["audio_tower"]
mask = inputs["input_features_mask"][0].bool()
valid_frames = int(mask.sum())
num_tokens = (valid_frames + 7) // 8
speaker_logits = audio.speaker_logits[0].float()
probs = speaker_logits.sigmoid().unflatten(0, (-1, 8)).mean(1)
distance = (probs - 0.5).abs()
valid_distance = distance[:num_tokens]
flat = int(valid_distance.argmin())
speaker = {
    "threshold": 0.5,
    "min_distance": float(valid_distance.min()),
    "min_distance_frame": flat // valid_distance.shape[1],
    "min_distance_speaker": flat % valid_distance.shape[1],
    "min_distance_probability": float(probs[:num_tokens].flatten()[flat]),
    "active_frames_per_speaker": (probs[:num_tokens] > 0.5).sum(0).tolist(),
}

logits = torch.stack([step[0] for step in decoded.logits])
margins = []
for step in logits:
    pair = step.float().topk(2).values.tolist()
    margins.append(pair[0] - pair[1])
prefill_hidden = torch.stack([h[0] for h in decoded.hidden_states[0]])
decode_hidden = (
    torch.stack([torch.stack([h[0, -1] for h in step]) for step in decoded.hidden_states[1:]])
    if len(decoded.hidden_states) > 1
    else torch.empty(0)
)

previous = json.loads((root / "reference.json").read_text())
result = {
    "model": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
    "revision": root.name,
    "weights_sha256": WEIGHTS_SHA256,
    "fixture_pcm16_sha256": pcm_hash,
    "device": torch.cuda.get_device_name(),
    "dtype": "bfloat16",
    "weight_reader": "safetensors pread, sequential, CUDA-only placement",
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "audit": audit,
    "prompt_ids": inputs["input_ids"][0].tolist(),
    "valid_frames": valid_frames,
    "padded_frames": int(mask.shape[0]),
    "audio_tokens": num_tokens,
    "generated_ids": tokens,
    "transcript": processor.tokenizer.decode(tokens, skip_special_tokens=True),
    "top_two_logit_margins": margins,
    "logits_dtype": str(logits.dtype),
    "speaker_activity": speaker,
    "hidden_states_per_step": len(decoded.hidden_states[0]),
    "matches_reference_json": {
        "prompt_ids": previous["prompt_ids"] == inputs["input_ids"][0].tolist(),
        "generated_ids": previous["generated_ids"] == tokens,
        "top_two_logit_margins": previous["top_two_logit_margins"] == margins,
    },
}
tensors = {
    "input_features": inputs["input_features"][0].float(),
    "input_features_mask": inputs["input_features_mask"][0].to(torch.int64),
    "speaker_logits": speaker_logits,
    "speaker_probabilities": probs,
    "asr_last_hidden_state": audio.asr_last_hidden_state[0].float(),
    "audio_last_hidden_state": audio.last_hidden_state[0].float(),
    "audio_embeds": captured["projector"][0].float(),
    "prefill_hidden_states": prefill_hidden,
    "decode_hidden_states": decode_hidden,
    "logits": logits,
}
tensors = {name: tensor.detach().to("cpu").contiguous() for name, tensor in tensors.items()}
partial = root / "parity-reference.safetensors.partial"
save_file(tensors, str(partial))
partial.replace(root / "parity-reference.safetensors")
output = root / "parity-reference.json.partial"
output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
output.replace(root / "parity-reference.json")
print(json.dumps({k: result[k] for k in ("speaker_activity", "matches_reference_json", "logits_dtype")}, indent=2))
print(result["transcript"])
