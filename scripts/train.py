"""Usage: python scripts/train.py --config configs/train.json [--resume ...]."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make execution from the repository root work without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stablevc.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int, help="Override the total optimizer step limit")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    with args.config.open() as handle:
        config = json.load(handle)
    options = config.setdefault("training", {})
    for key, value in [("max_steps", args.max_steps), ("device", args.device),
                       ("output_dir", str(args.output_dir) if args.output_dir else None)]:
        if value is not None:
            options[key] = value
    train(config, args.resume)


if __name__ == "__main__":
    main()
