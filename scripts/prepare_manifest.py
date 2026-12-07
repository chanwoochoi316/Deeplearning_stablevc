"""Build disjoint utterance-level train/validation manifests, grouped by speaker."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--speaker-depth", type=int, default=0,
                        help="Speaker folder index relative to root: speaker/chapter/file => 0")
    parser.add_argument("--min-seconds", type=float, default=6.0)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--n-references", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1 or args.n_references < 1 or args.min_seconds <= 0:
        parser.error("Require 0 < val-fraction < 1, n-references >= 1, min-seconds > 0")
    root = args.audio_root.resolve()
    if not root.is_dir() or args.speaker_depth < 0:
        parser.error("audio-root must exist and speaker-depth must be nonnegative")
    speakers = defaultdict(list)
    skipped = 0
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".wav", ".flac"} or not path.is_file():
            continue
        relative = path.relative_to(root)
        if len(relative.parts) <= args.speaker_depth + 1:
            raise ValueError(f"No speaker folder at depth {args.speaker_depth}: {relative}")
        try:
            info = sf.info(str(path))
        except (RuntimeError, sf.LibsndfileError) as exc:
            print(f"Skipping unreadable {path}: {exc}")
            skipped += 1
            continue
        if info.duration < args.min_seconds:
            skipped += 1
            continue
        speakers[relative.parts[args.speaker_depth]].append(str(path))
    rng = random.Random(args.seed)
    train, val = [], []
    minimum = args.n_references + 1
    for speaker, paths in sorted(speakers.items()):
        if len(paths) < 2 * minimum:
            print(f"Skipping speaker {speaker}: need >= {2 * minimum} eligible recordings")
            skipped += len(paths)
            continue
        rng.shuffle(paths)
        n_val = min(max(minimum, round(len(paths) * args.val_fraction)), len(paths) - minimum)
        for split, selected in [(val, paths[:n_val]), (train, paths[n_val:])]:
            split.extend({"audio": p, "speaker": speaker} for p in selected)
    if not train or not val:
        raise ValueError("No usable split; check folder layout, durations, and recordings per speaker")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("val", val)]:
        target = args.output_dir / f"{name}.jsonl"
        with target.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{target}: {len(rows)} utterances, {len(set(r['speaker'] for r in rows))} speakers")
    print(f"Skipped recordings: {skipped}. DNSMOS filtering is not performed by this script.")


if __name__ == "__main__":
    main()
