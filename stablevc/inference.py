"""Checkpoint loading and timed, one-case-at-a-time conversion."""
from __future__ import annotations

import importlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import soundfile as sf
import torch

from .config import StableVCConfig
from .model import StableVC
from .training import attach_pretrained, seed_everything
from .experiment_io import case_seed, file_hash, load_audio, read_cases, write_jsonl


def attach_vocoder(model, settings, device):
    if settings.get("vocoder_factory"):
        module, name = settings["vocoder_factory"].split(":", 1)
        generator = getattr(importlib.import_module(module), name)(
            config=model.config, device=str(device), settings=settings)
    else:
        from .pretrained import load_hifigan, validate_hifigan_config
        validate_hifigan_config(model.config, settings)
        generator = load_hifigan(settings.get("directory", "pretrained"),
                                 settings.get("hifigan_repo_dir"), str(device))
    if isinstance(generator, torch.nn.Module):
        generator.to(device).eval().requires_grad_(False)
    model.vocoder.set_external_generator(lambda mel: generator(mel))


def load_checkpoint(path, device="cpu", runtime=None, allow_smoke=False):
    device = torch.device(device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("version") != 2:
        raise ValueError("Checkpoint predates the corrected prior/mel path; retrain with architecture version 2")
    config = checkpoint["config"]
    if config.get("smoke_test", False) and not allow_smoke:
        raise ValueError("Random-encoder smoke checkpoint cannot be used for a real experiment")
    model = StableVC(StableVCConfig(**config.get("model", {}))).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    if not config.get("smoke_test", False):
        settings = {**config.get("pretrained", {}), **(runtime or {})}
        # The centroid tensor is already in the checkpoint. Supply it directly
        # rather than silently replacing it with a different local codebook.
        attach_pretrained(model, settings, torch.device(device), load_centroids=False)
        attach_vocoder(model, settings, device)
    model.eval()
    return model, config


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def case_inputs(row, sample_rate, device):
    source = load_audio(row["source"], sample_rate)
    style = load_audio(row["style"], sample_rate)
    references = [load_audio(path, sample_rate) for path in row["timbre"]]
    # Independent reference mel extraction; fixed common crop avoids padding.
    shortest = min(len(waveform) for waveform in references)
    reference = torch.stack([waveform[:shortest] for waveform in references]).unsqueeze(0)
    return (source.unsqueeze(0).to(device), torch.tensor([len(source)], device=device),
            style.unsqueeze(0).to(device), reference.to(device))


@torch.inference_mode()
def convert_cases(model, cases_path, output_dir, steps=10, seed=42, warmup=1,
                  checkpoint_path=None, overwrite=False, smoke=False):
    if steps < 1 or warmup < 0:
        raise ValueError("steps >= 1 and warmup >= 0 required")
    rows = read_cases(cases_path)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Nonempty output: {output_dir}; pass --overwrite or choose another directory")
    device = next(model.parameters()).device
    sr = model.config.mel_sample_rate
    results = []
    for index, row in enumerate(rows):
        inputs = case_inputs(row, model.config.sample_rate, device)
        if index == 0:
            for _ in range(warmup):
                seed_everything(case_seed(seed, row["id"]))
                model.convert(*inputs, n_euler_steps=steps)
        seed_everything(case_seed(seed, row["id"]))
        sync(device)
        started = time.perf_counter()
        converted = model.convert(*inputs, n_euler_steps=steps)
        sync(device)
        elapsed = time.perf_counter() - started
        frames = int(converted["lengths"][0])
        waveform = converted["waveform"][0, :frames * model.config.mel_hop_length].float().cpu()
        if not smoke and waveform.numel() != frames * model.config.mel_hop_length:
            raise ValueError("Vocoder output length does not match mel_hop_length")
        if not waveform.numel() or not torch.isfinite(waveform).all():
            raise FloatingPointError(f"Invalid waveform: {row['id']}")
        audio_path = output_dir / (row["id"] + ".wav")
        # Float WAV preserves samples; no peak-normalization that would change metrics.
        sf.write(audio_path, waveform.numpy(), sr, subtype="FLOAT")
        results.append({**row, "generated": str(audio_path), "sample_rate": sr,
                        "duration_seconds": waveform.numel() / sr, "elapsed_seconds": elapsed,
                        "rtf": elapsed / (waveform.numel() / sr), "steps": steps,
                        "seed": case_seed(seed, row["id"]), "smoke_test": smoke})
        print(f"[{index + 1}/{len(rows)}] {row['id']}: {waveform.numel()/sr:.2f}s, RTF={results[-1]['rtf']:.4f}", flush=True)
    write_jsonl(output_dir / "results.jsonl", results)
    # Count acoustic trainable architecture, excluding frozen extractors/vocoder
    # and the training-only adversarial classifier.
    acoustic_modules = [model.content_in_proj, model.content_module, model.duration_module,
                        model.style_encoder, model.flow_matching]
    parameters = sum(p.numel() for module in acoustic_modules for p in module.parameters() if p.requires_grad)
    metadata = {"architecture_version": 2, "model": asdict(model.config), "steps": steps,
                "seed": seed, "warmup": warmup, "smoke_test": smoke,
                "device": str(device), "torch": torch.__version__,
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "acoustic_parameters": parameters, "cases_sha256": file_hash(cases_path),
                "checkpoint": str(Path(checkpoint_path).resolve()) if checkpoint_path else None,
                "checkpoint_sha256": file_hash(checkpoint_path) if checkpoint_path else None,
                "timing_scope": "content/style/timbre encoding + duration + CFM + vocoder; excludes file I/O"}
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2))
    return output_dir / "results.jsonl"
