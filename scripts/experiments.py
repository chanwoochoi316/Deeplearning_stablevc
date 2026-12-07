"""Prepare, train, convert, score, and collect StableVC main/ablation experiments."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stablevc.experiments import (VARIANTS, collect_summaries, evaluate_suite,
                                  evaluation_plan, prepare_cases, train_suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="Offline tiny training + all 12 evaluation jobs")
    smoke.add_argument("--output-dir", default="results/smoke-experiments")
    preflight = sub.add_parser("preflight", help="Check real adapters/backward/vocoder before training")
    preflight.add_argument("--config", default="configs/train.json")
    preflight.add_argument("--device", default="cpu")
    preflight.add_argument("--output-dir", default="results/preflight")
    preflight.add_argument("--metric-settings", help="Also load/probe ASR, SV, UTMOS, pitch models")
    prepare = sub.add_parser("prepare", help="Build fixed Table 1/2 pair manifests")
    for name in ["sources", "timbres", "styles", "training-manifest"]:
        prepare.add_argument("--" + name, required=True)
    prepare.add_argument("--output-dir", default="data/eval")
    prepare.add_argument("--samples", type=int, default=200)
    prepare.add_argument("--n-references", type=int, default=2)
    prepare.add_argument("--seed", type=int, default=42)
    for name in ["plan", "train", "run", "collect"]:
        command = sub.add_parser(name)
        command.add_argument("--config", default="configs/experiments.json")
        if name == "train":
            command.add_argument("--variants", nargs="+", choices=list(VARIANTS))
            command.add_argument("--resume", action="store_true")
        if name == "run":
            command.add_argument("--jobs", nargs="+")
            command.add_argument("--allow-smoke", action="store_true")
            command.add_argument("--overwrite", action="store_true")
    convert = sub.add_parser("convert", help="Batch conversion from one trained checkpoint")
    convert.add_argument("--checkpoint", required=True)
    convert.add_argument("--cases", required=True)
    convert.add_argument("--output-dir", required=True)
    convert.add_argument("--device", default="cpu")
    convert.add_argument("--steps", type=int, default=10)
    convert.add_argument("--seed", type=int, default=42)
    convert.add_argument("--warmup", type=int, default=1)
    convert.add_argument("--runtime", help="JSON file overriding pretrained paths/factories")
    convert.add_argument("--allow-smoke", action="store_true")
    convert.add_argument("--overwrite", action="store_true")
    score = sub.add_parser("score", help="Score our outputs or external baseline results")
    score.add_argument("--results", required=True)
    score.add_argument("--device", default="cpu")
    score.add_argument("--metrics", nargs="+", default=["wer", "secs", "utmos", "pitch", "rtf"])
    score.add_argument("--settings", help="JSON metric-model settings")
    score.add_argument("--allow-smoke", action="store_true")
    pack = sub.add_parser("listening-pack")
    pack.add_argument("--systems", required=True, help="JSON mapping system name to results.jsonl")
    pack.add_argument("--output-dir", required=True)
    pack.add_argument("--listeners", type=int, default=20)
    pack.add_argument("--seed", type=int, default=42)
    ratings = sub.add_parser("listening-score")
    ratings.add_argument("--ratings", required=True)
    ratings.add_argument("--key", required=True)
    ratings.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "smoke":
        from stablevc.experiments import smoke_suite
        print(json.dumps(smoke_suite(args.output_dir), indent=2))
    elif args.command == "preflight":
        from stablevc.experiments import preflight
        settings = json.loads(Path(args.metric_settings).read_text()) if args.metric_settings else None
        print(json.dumps(preflight(json.loads(Path(args.config).read_text()), args.device, args.output_dir, settings), indent=2))
    elif args.command == "prepare":
        prepare_cases(args.sources, args.timbres, args.styles, args.training_manifest,
                      args.output_dir, args.samples, args.n_references, args.seed)
    elif args.command in {"plan", "train", "run", "collect"}:
        suite = json.loads(Path(args.config).read_text())
        if args.command == "plan":
            print(json.dumps(evaluation_plan(suite), indent=2))
        elif args.command == "train":
            train_suite(suite, args.variants, args.resume)
        elif args.command == "run":
            print(json.dumps(evaluate_suite(suite, args.allow_smoke, args.overwrite, args.jobs), indent=2))
        else:
            print(json.dumps(collect_summaries(suite), indent=2))
    elif args.command == "convert":
        from stablevc.inference import convert_cases, load_checkpoint
        runtime = json.loads(Path(args.runtime).read_text()) if args.runtime else None
        model, config = load_checkpoint(args.checkpoint, args.device, runtime, args.allow_smoke)
        convert_cases(model, args.cases, args.output_dir, args.steps, args.seed, args.warmup,
                      args.checkpoint, args.overwrite, config.get("smoke_test", False))
    elif args.command == "score":
        from stablevc.evaluation import evaluate_results
        settings = json.loads(Path(args.settings).read_text()) if args.settings else {}
        print(json.dumps(evaluate_results(args.results, settings, args.metrics, args.device, args.allow_smoke), indent=2))
    elif args.command == "listening-pack":
        from stablevc.listening import create_pack
        create_pack(json.loads(Path(args.systems).read_text()), args.output_dir, args.seed, args.listeners)
    else:
        from stablevc.listening import summarize_ratings
        print(json.dumps(summarize_ratings(args.ratings, args.key, args.output), indent=2))


if __name__ == "__main__":
    main()
