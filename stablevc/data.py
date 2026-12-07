"""JSONL audio datasets for reconstruction training (no padded prompt frames)."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset


def load_crop(path, samples, sample_rate, rng):
    """Seek native-rate audio instead of decoding an entire audiobook chapter.

    Crop selection is identical to the original full-read implementation.
    Preserve full-context resampling for inputs with a different sample rate.
    """
    info = sf.info(path)
    if info.samplerate == sample_rate:
        if info.frames < samples:
            raise ValueError(f"{path}: {info.duration:.3f}s is shorter than required {samples/sample_rate:.3f}s")
        start = rng.randint(0, info.frames - samples)
        audio, _ = sf.read(path, start=start, frames=samples, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(audio).mean(dim=1)
    else:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = torchaudio.functional.resample(torch.from_numpy(audio).mean(dim=1), sr, sample_rate)
        if waveform.numel() < samples:
            raise ValueError(f"{path}: {waveform.numel()/sample_rate:.3f}s is shorter than required {samples/sample_rate:.3f}s")
        start = rng.randint(0, waveform.numel() - samples)
        waveform = waveform[start:start + samples]
    if waveform.numel() != samples or not torch.isfinite(waveform).all():
        raise ValueError(f"Short read/non-finite audio: {path}")
    return waveform.contiguous()


def read_manifest(path):
    """Rows: {audio: path relative to manifest, speaker: stable string ID}."""
    path = Path(path).resolve()
    rows = []
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("audio"), str) or not isinstance(row.get("speaker"), str):
                raise ValueError(f"{path}:{line_no}: audio and speaker must be strings")
            audio = (path.parent / row["audio"]).resolve()
            if not audio.is_file():
                raise FileNotFoundError(audio)
            rows.append({"audio": str(audio), "speaker": row["speaker"]})
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    paths = [r["audio"] for r in rows]
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate audio paths in {path}")
    return rows


class ReconstructionDataset(Dataset):
    """A source plus other utterances of its speaker as timbre reference.

    Fixed-size crops deliberately avoid padding: the current model does not
    propagate style/reference length masks. Never repeat/pad short recordings.
    Randomness depends on epoch/index, so workers and resume do not alter crops.
    """

    def __init__(self, rows, speaker_to_id, sample_rate=16000, crop_seconds=6.0,
                 reference_seconds=3.0, n_references=2, seed=42, reference_mode="other"):
        self.rows = rows
        self.speaker_to_id = speaker_to_id
        self.sample_rate = sample_rate
        self.source_samples = round(crop_seconds * sample_rate)
        self.reference_samples = round(reference_seconds * sample_rate)
        self.n_references = n_references
        self.seed = seed
        if reference_mode not in {"other", "source"}:
            raise ValueError("reference_mode must be other or source")
        self.reference_mode = reference_mode
        self.epoch = 0
        if min(self.source_samples, self.reference_samples, n_references) <= 0:
            raise ValueError("Crop lengths and n_references must be positive")
        self.by_speaker = defaultdict(list)
        for i, row in enumerate(rows):
            if row["speaker"] not in speaker_to_id:
                raise ValueError(f"Unknown speaker: {row['speaker']}")
            self.by_speaker[row["speaker"]].append(i)
        for speaker, indices in self.by_speaker.items():
            if reference_mode == "other" and len(indices) < n_references + 1:
                raise ValueError(f"Speaker {speaker!r} needs at least {n_references + 1} "
                                 "distinct recordings (source + references)")

    def __len__(self):
        return len(self.rows)

    def _crop(self, index, samples, rng):
        return load_crop(self.rows[index]["audio"], samples, self.sample_rate, rng)

    def __getitem__(self, index):
        rng = random.Random(self.seed + self.epoch * 1000000007 + index)
        row = self.rows[index]
        if self.reference_mode == "source":
            source = self._crop(index, self.source_samples, rng)
            return {"source": source, "source_lengths": self.source_samples,
                    "reference": source.unsqueeze(0).clone(),
                    "speaker_ids": self.speaker_to_id[row["speaker"]]}
        candidates = [i for i in self.by_speaker[row["speaker"]] if i != index]
        references = rng.sample(candidates, self.n_references)
        source = self._crop(index, self.source_samples, rng)
        # Extract reference mels separately in TimbreExtractor; no artificial
        # waveform join boundaries and no padded reference frames.
        reference = torch.stack([self._crop(i, self.reference_samples, rng) for i in references])
        return {"source": source, "source_lengths": self.source_samples,
                "reference": reference, "speaker_ids": self.speaker_to_id[row["speaker"]]}


class SyntheticDataset(Dataset):
    """Small deterministic random waveforms, strictly for runner smoke tests."""

    def __init__(self, size=8, samples=3200, n_speakers=2, seed=42):
        self.size, self.samples, self.n_speakers, self.seed = size, samples, n_speakers, seed
        self.epoch = 0

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 1000000007 + index)
        return {"source": torch.randn(self.samples, generator=generator) * 0.1,
                "source_lengths": self.samples,
                "reference": torch.randn(self.samples, generator=generator) * 0.1,
                "speaker_ids": index % self.n_speakers}
