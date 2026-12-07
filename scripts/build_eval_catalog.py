"""Build evaluation catalogs from speaker folders, optional style folders/texts."""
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speaker-depth", type=int, default=0)
    parser.add_argument("--speaker-prefix", default="")
    parser.add_argument("--speakers", nargs="+")
    parser.add_argument("--style-depth", type=int)
    parser.add_argument("--transcripts-root", type=Path)
    parser.add_argument("--mic-suffix", help="Select only stems ending in e.g. _mic1; remove it for transcript lookup")
    parser.add_argument("--require-text", action="store_true")
    parser.add_argument("--allowlist", type=Path, help="One audio-root-relative selected file per line")
    parser.add_argument("--min-seconds", type=float, default=0.5)
    parser.add_argument("--max-per-group", type=int, default=0, help="0=all; otherwise sample per speaker/style group")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.speaker_depth < 0 or (args.style_depth is not None and args.style_depth < 0):
        parser.error("Folder depths must be nonnegative")
    if args.max_per_group < 0 or args.min_seconds <= 0 or not args.audio_root.is_dir():
        parser.error("Invalid root, max-per-group, or min-seconds")
    allow = set(args.allowlist.read_text().splitlines()) if args.allowlist else None
    groups = defaultdict(list)
    for path in sorted(args.audio_root.rglob("*")):
        if path.suffix.lower() not in {".wav", ".flac"} or not path.is_file():
            continue
        relative = path.relative_to(args.audio_root)
        if allow is not None and relative.as_posix() not in allow:
            continue
        parts = relative.parts
        if len(parts) <= args.speaker_depth + 1:
            raise ValueError(f"Missing speaker folder: {path}")
        speaker = parts[args.speaker_depth]
        if args.speakers and speaker not in args.speakers:
            continue
        if args.mic_suffix and not path.stem.endswith(args.mic_suffix):
            continue
        if sf.info(str(path)).duration < args.min_seconds:
            continue
        row = {"audio": str(path.resolve()), "speaker": args.speaker_prefix + speaker}
        if args.style_depth is not None:
            if len(parts) <= args.style_depth + 1:
                raise ValueError(f"Missing style folder: {path}")
            row["style"] = parts[args.style_depth]
        if args.transcripts_root:
            stem = path.stem[:-len(args.mic_suffix)] if args.mic_suffix else path.stem
            candidates = [args.transcripts_root / speaker / (stem + ".txt"),
                          args.transcripts_root / (stem + ".txt")]
            transcript = next((candidate for candidate in candidates if candidate.is_file()), None)
            if transcript:
                row["text"] = transcript.read_text().strip()
        if args.require_text and not row.get("text"):
            raise FileNotFoundError(f"No nonempty transcript for {path}")
        groups[(row["speaker"], row.get("style"))].append(row)
    rng = random.Random(args.seed)
    selected = []
    for rows in groups.values():
        selected.extend(rng.sample(rows, min(len(rows), args.max_per_group)) if args.max_per_group else rows)
    if not selected:
        raise ValueError("No matching audio")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    print(f"Saved {len(selected)} files, {len(groups)} speaker/style groups to {args.output}")
    if args.style_depth is not None:
        print("Style sampling does not estimate emotional intensity; use --allowlist for curated high-intensity prompts.")


if __name__ == "__main__":
    main()
