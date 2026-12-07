"""Objective evaluation for generated speech; never substitutes random metrics."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from .experiment_io import load_audio, read_jsonl, write_jsonl


def load_ctc_asr(source, device, token=None):
    """Native strict loading preserves legacy speech-model weight-norm keys."""
    from transformers import AutoConfig, AutoModelForCTC
    from huggingface_hub import hf_hub_download
    directory = Path(source)
    model = AutoModelForCTC.from_config(AutoConfig.from_pretrained(source, token=token))
    if (directory / "pytorch_model.bin").is_file():
        state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    elif (directory / "model.safetensors").is_file():
        from safetensors.torch import load_file
        state = load_file(str(directory / "model.safetensors"), device="cpu")
    else:
        path = hf_hub_download(source, "pytorch_model.bin", token=token)
        state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def normalize_text(text):
    # English ASR protocol: lowercase, punctuation removed, whitespace collapsed.
    return re.sub(r"[^\w\s']", " ", text.lower()).replace("_", " ").split()


def word_errors(reference, hypothesis):
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    if not reference:
        raise ValueError("WER requires nonempty reference words")
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        current = [i]
        for j, candidate in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (word != candidate)))
        previous = current
    return previous[-1], len(reference)


def aligned_pitch_metrics(generated_f0, reference_f0):
    import librosa
    generated = np.asarray(generated_f0)
    reference = np.asarray(reference_f0)
    generated = generated[np.isfinite(generated) & (generated > 0)]
    reference = reference[np.isfinite(reference) & (reference > 0)]
    if min(len(generated), len(reference)) < 3:
        return {"corr": None, "rmse_hz": None, "pitch_status": "insufficient_voiced_frames"}
    _, path = librosa.sequence.dtw(X=generated[None], Y=reference[None], metric="euclidean")
    x, y = generated[path[:, 0]], reference[path[:, 1]]
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    corr = float(np.corrcoef(x, y)[0, 1]) if min(np.std(x), np.std(y)) > 1e-8 else None
    return {"corr": corr, "rmse_hz": rmse,
            "pitch_status": "ok" if corr is not None else "constant_pitch"}


class MetricModels:
    def __init__(self, settings, metrics, device):
        self.device = torch.device(device)
        self.settings, self.metrics = settings, set(metrics)
        self.asr = self.processor = self.speaker = self.utmos = None
        self.embeddings, self.pitches = {}, {}
        if "wer" in self.metrics:
            from transformers import AutoProcessor
            source = settings.get("asr_model", "facebook/hubert-large-ls960-ft")
            # Public default needs no token. Ignore an expired cached login
            # without changing credentials used by the user's other projects.
            token = False if source == "facebook/hubert-large-ls960-ft" else None
            self.processor = AutoProcessor.from_pretrained(source, token=token)
            self.asr = load_ctc_asr(source, device, token=token)
        if "secs" in self.metrics:
            from .pretrained import load_wavlm_tdcnn_sv
            self.speaker = load_wavlm_tdcnn_sv(settings.get("pretrained_directory", "pretrained"),
                                               settings.get("unispeech_repo_dir"), str(device))
        if "utmos" in self.metrics:
            local = settings.get("utmos_repo")
            self.utmos = torch.hub.load(local or "tarepan/SpeechMOS:v1.2.0", "utmos22_strong",
                source="local" if local else "github", trust_repo=True).to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def transcribe(self, path):
        waveform = load_audio(path, 16000)
        values = self.processor(waveform.numpy(), sampling_rate=16000, return_tensors="pt")
        values = {name: value.to(self.device) for name, value in values.items()}
        logits = self.asr(**values).logits
        return self.processor.batch_decode(logits.argmax(-1))[0]

    @torch.inference_mode()
    def embedding(self, path):
        if path not in self.embeddings:
            waveform = load_audio(path, 16000).unsqueeze(0).to(self.device)
            value = self.speaker(waveform)
            self.embeddings[path] = torch.nn.functional.normalize(value.float(), dim=-1).cpu()
        return self.embeddings[path]

    @torch.inference_mode()
    def mos(self, path):
        waveform = load_audio(path, 16000).unsqueeze(0).to(self.device)
        return float(self.utmos(waveform, 16000).mean())

    def pitch(self, path):
        if path not in self.pitches:
            import librosa
            waveform = load_audio(path, 16000).numpy()
            if len(waveform) < 1024:
                self.pitches[path] = np.array([])
            else:
                f0, _, _ = librosa.pyin(waveform, sr=16000, fmin=self.settings.get("f0_min", 50),
                    fmax=self.settings.get("f0_max", 600), frame_length=1024, hop_length=320)
                self.pitches[path] = f0
        return self.pitches[path]


def summarize_scores(rows, metrics):
    summary = {"utterances": len(rows), "metrics": list(metrics), "coverage": {}}
    for name in ["secs", "utmos", "corr", "rmse_hz"]:
        values = [row[name] for row in rows if row.get(name) is not None]
        if values:
            summary[name] = float(np.mean(values))
        if name in {"corr", "rmse_hz"} and "pitch" not in metrics:
            continue
        if name in {"secs", "utmos"} and name not in metrics:
            continue
        summary["coverage"][name] = len(values)
    if "wer" in metrics:
        words = sum(row["reference_words"] for row in rows)
        summary["wer_percent"] = 100 * sum(row["word_errors"] for row in rows) / words
        summary["reference_words"] = words
    if "rtf" in metrics:
        timed = [row for row in rows if row.get("elapsed_seconds") is not None]
        summary["coverage"]["rtf"] = len(timed)
        if timed:
            summary["rtf"] = sum(row["elapsed_seconds"] for row in timed) / sum(row["duration_seconds"] for row in timed)
    return summary


def evaluate_results(results_path, settings=None, metrics=None, device="cpu", allow_smoke=False):
    settings = settings or {}
    metrics = metrics or ["wer", "secs", "utmos", "pitch", "rtf"]
    if not set(metrics) <= {"wer", "secs", "utmos", "pitch", "rtf"} or not metrics:
        raise ValueError("Unknown/empty metric list")
    results_path = Path(results_path)
    rows = read_jsonl(results_path)
    smoke = any(row.get("smoke_test", False) for row in rows)
    if smoke and (not allow_smoke or set(metrics) - {"pitch", "rtf"}):
        raise ValueError("Smoke audio may only run explicitly enabled pitch/RTF pipeline checks")
    for row in rows:
        # Accept external baseline outputs using the same result schema.
        for key in ["generated", "style"]:
            row[key] = str((results_path.resolve().parent / row[key]).resolve())
        row["timbre"] = [str((results_path.resolve().parent / p).resolve()) for p in row["timbre"]]
        if not Path(row["generated"]).is_file():
            raise FileNotFoundError(row["generated"])
    models = MetricModels(settings, metrics, device)
    scored = []
    for i, row in enumerate(rows):
        result = {"id": row["id"]}
        if "wer" in metrics:
            hypothesis = models.transcribe(row["generated"])
            errors, words = word_errors(row["text"], hypothesis)
            result.update(hypothesis=hypothesis, reference_text=row["text"],
                          word_errors=errors, reference_words=words, wer_percent=100 * errors / words)
        if "secs" in metrics:
            reference = torch.cat([models.embedding(path) for path in row["timbre"]]).mean(0, keepdim=True)
            result["secs"] = float(torch.nn.functional.cosine_similarity(models.embedding(row["generated"]), reference).mean())
        if "utmos" in metrics:
            result["utmos"] = models.mos(row["generated"])
        if "pitch" in metrics:
            result.update(aligned_pitch_metrics(models.pitch(row["generated"]), models.pitch(row["style"])))
        if "rtf" in metrics:
            result["elapsed_seconds"] = row.get("elapsed_seconds")
            result["duration_seconds"] = row.get("duration_seconds")
            if result["elapsed_seconds"] is not None and (result["duration_seconds"] is None or result["duration_seconds"] <= 0):
                raise ValueError("RTF requires positive duration_seconds")
        for key, value in result.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise FloatingPointError(f"Non-finite {key} for {row['id']}")
        scored.append(result)
        print(f"Scored {i + 1}/{len(rows)}: {row['id']}", flush=True)
    write_jsonl(results_path.parent / "scores.jsonl", scored)
    summary = summarize_scores(scored, metrics)
    summary.update(smoke_test=smoke, settings=settings,
                   protocol={"wer": "corpus edit distance; lowercase/punctuation removal, apostrophes retained",
                             "secs": "cosine against mean reference embedding",
                             "pitch": "pYIN 50-600 Hz, 20ms hop; voiced-only Hz DTW; utterance mean",
                             "utmos": "SpeechMOS utmos22_strong v1.2.0; mean over utterances"})
    (results_path.parent / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
