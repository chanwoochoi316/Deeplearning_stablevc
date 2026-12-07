"""Fit content centroids on TRAIN audio using the same WavLM adapter as training."""
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch
import torchaudio
from sklearn.cluster import MiniBatchKMeans

from stablevc.config import StableVCConfig
from stablevc.data import load_crop, read_manifest
from stablevc.pretrained import load_wavlm_large


def fit_centroids(feature_batches, n_clusters, batch_frames, seed):
    """Bound memory by one feature batch plus batch_frames; reject short corpora."""
    if batch_frames < n_clusters or n_clusters < 1:
        raise ValueError("batch_frames must be >= n_clusters >= 1")
    estimator = MiniBatchKMeans(n_clusters=n_clusters, batch_size=batch_frames,
                               random_state=seed, n_init=3)
    pending, pending_size, initialized, total = [], 0, False, 0
    for features in feature_batches:
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or not np.isfinite(features).all():
            raise ValueError("Expected finite (frames, feature_dim) feature arrays")
        pending.append(features)
        pending_size += len(features)
        total += len(features)
        if pending_size >= batch_frames:
            estimator.partial_fit(np.concatenate(pending))
            pending, pending_size, initialized = [], 0, True
    if pending_size:
        if not initialized and pending_size < n_clusters:
            raise ValueError(f"Only {total} frames for {n_clusters} clusters; supply more audio")
        estimator.partial_fit(np.concatenate(pending))
        initialized = True
    if not initialized:
        raise ValueError("No features to fit")
    return torch.from_numpy(estimator.cluster_centers_.copy()), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-utterances", type=int, default=10000, help="0 = all training audio")
    parser.add_argument("--frames-per-utterance", type=int, default=200)
    parser.add_argument("--batch-frames", type=int, default=10000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get("smoke_test", False):
        parser.error("K-means fitting requires a real training config")
    if args.max_utterances < 0 or args.frames_per_utterance < 1:
        parser.error("max-utterances must be >= 0 and frames-per-utterance >= 1")
    c = StableVCConfig(**config.get("model", {}))
    if args.batch_frames < c.n_kmeans_clusters:
        parser.error("batch-frames must be >= model.n_kmeans_clusters")
    settings = config["pretrained"]
    destination = Path(settings["centroids"])
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"{destination} exists; use --overwrite to replace it")
    rows = read_manifest(config["data"]["train_manifest"])
    seed = config.get("seed", 42)
    rng = random.Random(seed)
    rng.shuffle(rows)
    if args.max_utterances:
        rows = rows[:args.max_utterances]
    device = torch.device(args.device)
    if settings.get("factory"):
        module, function = settings["factory"].split(":", 1)
        encoder = getattr(importlib.import_module(module), function)(
            config=c, device=str(device), settings=settings)["content"]
    else:
        encoder = load_wavlm_large(settings.get("directory", "pretrained"), str(device))
    crop_samples = round(config["data"].get("crop_seconds", 6.0) * c.sample_rate)
    if crop_samples < 1:
        raise ValueError("crop_seconds must be positive")

    def features():
        with torch.no_grad():
            for index, row in enumerate(rows):
                waveform = load_crop(row["audio"], crop_samples, c.sample_rate, rng)
                output = encoder(waveform.unsqueeze(0).to(device))
                if output.ndim != 3 or output.shape[0] != 1 or output.shape[-1] != c.content_ssl_dim:
                    raise ValueError("Content adapter shape differs from model.content_ssl_dim")
                sampled = rng.sample(range(output.shape[1]), min(args.frames_per_utterance, output.shape[1]))
                yield output[0, sampled].float().cpu().numpy()
                if (index + 1) % 100 == 0:
                    print(f"Extracted {index + 1}/{len(rows)} utterances", flush=True)

    centroids, frames = fit_centroids(features(), c.n_kmeans_clusters, args.batch_frames, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(centroids, temporary)
    temporary.replace(destination)
    metadata = {"config": config, "seed": seed, "utterances": len(rows), "frames": frames,
                "content_loader": config["pretrained"].get("factory") or "wavlm_native_strict_v1",
                "frames_per_utterance": args.frames_per_utterance, "batch_frames": args.batch_frames}
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {tuple(centroids.shape)} centroids to {destination}; frames={frames}")


if __name__ == "__main__":
    main()
