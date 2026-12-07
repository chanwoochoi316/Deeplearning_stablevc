"""Validated experiment manifests and consistent mono audio loading."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import soundfile as sf
import torch
import torchaudio


def read_jsonl(path):
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty JSONL: {path}")
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    temporary.replace(path)


def load_audio(path, sample_rate):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio).mean(1)
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f"Empty/non-finite audio: {path}")
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    return waveform


def read_cases(path):
    path = Path(path).resolve()
    rows = read_jsonl(path)
    ids = set()
    for row in rows:
        name = row.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in ids:
            raise ValueError("Case IDs must be unique and contain only letters, digits, '_' or '-'")
        ids.add(name)
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"{name}: ground-truth source text required")
        if not isinstance(row.get("timbre"), list) or not row["timbre"]:
            raise ValueError(f"{name}: timbre must be a nonempty path list")
        for key in ["source", "style"]:
            row[key] = str((path.parent / row[key]).resolve())
        row["timbre"] = [str((path.parent / value).resolve()) for value in row["timbre"]]
        for value in [row["source"], row["style"], *row["timbre"]]:
            if not Path(value).is_file():
                raise FileNotFoundError(value)
    return rows


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def case_seed(seed, case_id):
    return (seed + int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)) % (2**31)
