"""Blinded listening packs and utterance-bootstrap confidence intervals."""
from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from .experiment_io import read_jsonl, write_jsonl


def create_pack(systems, output_dir, seed=42, listeners=20):
    """systems maps display-private model names to conversion results.jsonl."""
    if listeners < 1 or not systems:
        raise ValueError("Positive listener count and nonempty systems required")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries, case_sets = [], []
    prompts = {}
    for system, path in systems.items():
        rows = read_jsonl(path)
        ids = [row["id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate cases: {system}")
        case_sets.append(set(ids))
        for row in rows:
            identity = (row["source"], row["style"], tuple(row["timbre"]))
            if row["id"] in prompts and prompts[row["id"]] != identity:
                raise ValueError("Listening systems must use identical prompts per case")
            prompts[row["id"]] = identity
            entries.append((system, row))
    if any(ids != case_sets[0] for ids in case_sets):
        raise ValueError("All systems need identical case IDs for paired listening")
    random.Random(seed).shuffle(entries)
    key, rating_rows = [], []
    for i, (system, row) in enumerate(entries):
        sample = f"sample_{i:05d}"
        audio_dir = output_dir / "audio" / sample
        audio_dir.mkdir(parents=True)
        files = {"generated": row["generated"], "style": row["style"], "source": row["source"],
                 **{f"timbre_{j}": path for j, path in enumerate(row["timbre"])}}
        for name, source in files.items():
            # Keep the original container suffix; do not rename FLAC bytes to WAV.
            destination = audio_dir / (name + Path(source).suffix.lower())
            shutil.copyfile(source, destination)
            files[name] = str(destination.relative_to(output_dir))
        key.append({"sample_id": sample, "system": system, "case_id": row["id"], "files": files})
        for listener in range(listeners):
            rating_rows.append({"listener_id": f"listener_{listener:03d}", "sample_id": sample,
                                "generated": files["generated"], "source": files["source"],
                                "timbre_prompts": ";".join(value for name, value in files.items() if name.startswith("timbre_")),
                                "style_prompt": files["style"], "nmos": "", "smos_p": "", "smos_s": ""})
    write_jsonl(output_dir / "PRIVATE_key.jsonl", key)
    with (output_dir / "ratings.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rating_rows[0]))
        writer.writeheader()
        writer.writerows(rating_rows)
    (output_dir / "instructions.txt").write_text(
        "Do not distribute PRIVATE_key.jsonl to listeners. Split ratings.csv by listener_id.\n"
        "Listen with headphones. Rate each dimension from 1 (lowest) to 5 (highest).\n"
        "nmos: naturalness of generated speech. smos_p: timbre similarity to timbre prompts.\n"
        "smos_s: style similarity to style prompt, independent of spoken words/timbre.\n"
        "Leave missing ratings blank. Preserve listener_id and sample_id when merging responses.\n")
    return output_dir / "ratings.csv"


def summarize_ratings(ratings_path, key_path, output_path, seed=42):
    key = {row["sample_id"]: row for row in read_jsonl(key_path)}
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    listeners = defaultdict(set)
    with open(ratings_path, newline="") as handle:
        for row in csv.DictReader(handle):
            sample = row["sample_id"]
            if sample not in key:
                raise ValueError(f"Unknown listening sample {sample}")
            pair = (row["listener_id"], sample)
            if not row["listener_id"] or pair in seen:
                raise ValueError("Missing listener or duplicate listener/sample rating")
            seen.add(pair)
            for metric in ["nmos", "smos_p", "smos_s"]:
                if not row[metric].strip():
                    continue
                score = float(row[metric])
                if not np.isfinite(score) or not 1 <= score <= 5:
                    raise ValueError("Listening scores must lie in [1,5]")
                system = key[sample]["system"]
                grouped[(system, metric)][key[sample]["case_id"]].append(score)
                listeners[(system, metric)].add(row["listener_id"])
    rng = np.random.default_rng(seed)
    summaries = []
    for (system, metric), utterances in sorted(grouped.items()):
        values = np.array([np.mean(scores) for scores in utterances.values()])
        bootstraps = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(2000)])
        summaries.append({"system": system, "metric": metric, "mean": float(values.mean()),
                          "ci95_low": float(np.quantile(bootstraps, 0.025)),
                          "ci95_high": float(np.quantile(bootstraps, 0.975)),
                          "utterances": len(values), "listeners": len(listeners[(system, metric)]),
                          "ratings": sum(len(scores) for scores in utterances.values())})
    Path(output_path).write_text(json.dumps({"bootstrap_unit": "utterance mean", "seed": seed,
                                            "results": summaries}, indent=2))
    return summaries
