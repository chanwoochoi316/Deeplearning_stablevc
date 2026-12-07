"""Reproducible Table 1-4 execution plans and evaluation pair construction."""
from __future__ import annotations

import copy
import gc
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from .data import read_manifest
from .experiment_io import read_jsonl, write_jsonl


VARIANTS = {
    "full": {},
    "no_prior_multi": {"model": {"use_timbre_prior": False},
                       "data": {"reference_mode": "source", "n_references": 1}},
    "no_gate": {"model": {"use_style_gate": False}},
    "no_grl": {"model": {"grl_lambda": 0.0}},
    "no_duration": {"model": {"use_duration": False}},
}


def preflight(config, device="cpu", output_dir="results/preflight", metric_settings=None):
    """Exercise real frozen adapters, a backward pass, and mel/vocoder compatibility."""
    import soundfile as sf
    from .config import StableVCConfig
    from .model import StableVC
    from .training import attach_pretrained, forward_batch, make_datasets, make_loader, seed_everything
    from .inference import attach_vocoder
    if config.get("smoke_test", False):
        raise ValueError("Use the smoke command for random-backend tests")
    seed_everything(config.get("seed", 42))
    device = torch.device(device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
    model = StableVC(StableVCConfig(**config.get("model", {}))).to(device)
    data, _, _, _ = make_datasets(config, model.config)
    batch = next(iter(make_loader(data, 1, 0, config.get("seed", 42))))
    settings = config.get("pretrained", {})
    attach_pretrained(model, settings, device)
    attach_vocoder(model, settings, device)
    model.style_grl.lambd = 1.0
    model.train()
    out = forward_batch(model, batch, device)
    if not all(torch.isfinite(value) for value in out.values()):
        raise FloatingPointError("Non-finite preflight loss")
    out["loss"].backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError("Non-finite preflight gradients")
    model.eval()
    with torch.no_grad():
        mel = model.timbre_extractor.mel_extractor(batch["source"].to(device))
        reconstructed = model.vocoder(mel)[0].cpu()
    if len(reconstructed) != mel.size(1) * model.config.mel_hop_length or not torch.isfinite(reconstructed).all():
        raise ValueError("Vocoder sample count or values do not match acoustic frontend")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    sf.write(root / "vocoder_reconstruction.wav", reconstructed.numpy(), model.config.mel_sample_rate, subtype="FLOAT")
    sf.write(root / "source.wav", batch["source"][0].numpy(), model.config.sample_rate, subtype="FLOAT")
    report = {"losses": {key: value.item() for key, value in out.items()}, "backward": "passed",
              "vocoder_length": "passed", "mel_sample_rate": model.config.mel_sample_rate,
              "note": "Listen to source.wav and vocoder_reconstruction.wav before long training"}
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if metric_settings is not None:
        from .evaluation import MetricModels
        metrics = MetricModels(metric_settings, ["wer", "secs", "utmos", "pitch"], device)
        path = str(root / "source.wav")
        report["metric_probe"] = {"asr_text": metrics.transcribe(path),
            "speaker_embedding_dimension": metrics.embedding(path).shape[-1], "utmos": metrics.mos(path),
            "f0_frames": len(metrics.pitch(path))}
    (root / "report.json").write_text(json.dumps(report, indent=2))
    return report


def smoke_suite(output_dir):
    """Standalone, download-free pipeline check with clearly marked outputs."""
    import numpy as np
    import soundfile as sf
    root = Path(output_dir).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose an empty smoke output directory")
    root.mkdir(parents=True, exist_ok=True)
    config_path = Path(__file__).resolve().parents[1] / "configs/smoke.json"
    config = json.loads(config_path.read_text())
    config["training"].update(max_steps=2, validate_every=1, save_every=1)
    (root / "base.json").write_text(json.dumps(config, indent=2))
    waveform = (np.sin(np.arange(6400) * 2 * np.pi * 180 / 16000) * 0.1).astype(np.float32)
    for name in ["source", "style", "timbre"]:
        sf.write(root / (name + ".wav"), waveform, 16000)
    case = {"id": "smoke", "source": str(root / "source.wav"), "style": str(root / "style.wav"),
            "timbre": [str(root / "timbre.wav")], "text": "smoke"}
    write_jsonl(root / "cases.jsonl", [case])
    suite = {"base_config": str(root / "base.json"), "checkpoint_root": str(root / "checkpoints"),
             "output_root": str(root / "evaluation"), "device": "cpu", "warmup": 0,
             "evaluation": {"main_vc": str(root / "cases.jsonl"), "main_style": str(root / "cases.jsonl")},
             "metrics": ["pitch", "rtf"]}
    (root / "suite.json").write_text(json.dumps(suite, indent=2))
    train_suite(suite)
    return evaluate_suite(suite, allow_smoke=True)


def variant_config(base, name, output_dir):
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant {name}")
    config = copy.deepcopy(base)
    # A suite base must describe the full model. Reject accidental partial baselines.
    for key in ["use_timbre_prior", "use_style_gate", "use_duration"]:
        if config.get("model", {}).get(key, True) is not True:
            raise ValueError(f"Base config must enable {key}")
    if config.get("model", {}).get("grl_lambda", 0.1) <= 0:
        raise ValueError("Base config must have positive grl_lambda")
    if config.get("data", {}).get("reference_mode", "other") != "other":
        raise ValueError("Base config must use other utterances as references")
    for section, patch in VARIANTS[name].items():
        config.setdefault(section, {}).update(patch)
    config.setdefault("training", {})["output_dir"] = str(output_dir)
    return config


def prepare_cases(sources_path, timbres_path, styles_path, training_path, output_dir,
                  samples=200, n_references=2, seed=42):
    if samples < 1 or n_references < 1:
        raise ValueError("samples and n_references must be positive")

    def catalog(path):
        base = Path(path).resolve().parent
        rows = read_jsonl(path)
        paths = set()
        for row in rows:
            if not isinstance(row.get("speaker"), str):
                raise ValueError("Every catalog row needs a globally consistent speaker string")
            row["audio"] = str((base / row["audio"]).resolve())
            if not Path(row["audio"]).is_file():
                raise FileNotFoundError(row["audio"])
            if row["audio"] in paths:
                raise ValueError("Duplicate audio path in evaluation catalog")
            paths.add(row["audio"])
        return rows

    sources, timbres, styles = catalog(sources_path), catalog(timbres_path), catalog(styles_path)
    if any(not row.get("text", "").strip() for row in sources):
        raise ValueError("All source rows require the ground-truth text")
    if any(not row.get("style") for row in styles):
        raise ValueError("Style catalog rows require a style label")
    train = read_manifest(training_path)
    training_speakers = {row["speaker"] for row in train}
    training_files = {row["audio"] for row in train}
    if training_speakers & {row["speaker"] for row in sources + timbres + styles}:
        raise ValueError("Evaluation speaker IDs overlap training speakers")
    if training_files & {row["audio"] for row in sources + timbres + styles}:
        raise ValueError("Evaluation files overlap training audio")
    by_speaker = defaultdict(list)
    for row in timbres:
        by_speaker[row["speaker"]].append(row["audio"])
    if any(len(paths) < n_references for paths in by_speaker.values()):
        raise ValueError("Every timbre speaker needs n_references distinct utterances")
    rng = random.Random(seed)
    speakers = sorted(by_speaker)
    # Interleave every timbre speaker with every supplied style prompt. With
    # 20 timbre speakers x 10 style prompts, samples=200 covers the full grid.
    pairs = [(speaker, style) for style in styles for speaker in speakers
             if speaker != style["speaker"]]
    if not pairs:
        raise ValueError("No distinct timbre/style speaker pair available")
    vc, transfer = [], []
    for i in range(samples):
        target, style = pairs[i % len(pairs)]
        candidates = [row for row in sources if row["speaker"] not in {target, style["speaker"]}
                      and row["audio"] != style["audio"]]
        if not candidates:
            raise ValueError("No source with distinct source/style/timbre speakers")
        source = rng.choice(candidates)
        references = rng.sample(sorted(by_speaker[target]), n_references)
        common = {"source": source["audio"], "text": source["text"], "timbre": references,
                  "source_speaker": source["speaker"], "timbre_speaker": target}
        vc.append({**common, "id": f"vc_{i:05d}", "style": source["audio"],
                   "style_speaker": source["speaker"], "task": "main_vc"})
        transfer.append({**common, "id": f"style_{i:05d}", "style": style["audio"],
                         "style_speaker": style["speaker"], "style_label": style["style"],
                         "task": "main_style"})
    output_dir = Path(output_dir)
    write_jsonl(output_dir / "main_vc.jsonl", vc)
    write_jsonl(output_dir / "main_style.jsonl", transfer)
    (output_dir / "protocol.json").write_text(json.dumps({"seed": seed, "samples_per_task": samples,
        "timbre_speakers": speakers, "style_prompts": len(styles), "reference_count": n_references,
        "training_speaker_overlap": False, "source_style_timbre_distinct_in_transfer": True}, indent=2))


def train_suite(suite, variants=None, resume=False):
    from .training import train
    base = json.loads(Path(suite["base_config"]).read_text())
    root = Path(suite["checkpoint_root"])
    for name in variants or list(VARIANTS):
        directory = root / name
        config = variant_config(base, name, directory)
        config_path = root / "configs" / (name + ".json")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2))
        last = directory / "last.pt"
        train(config, resume=last if resume and last.is_file() else None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluation_plan(suite):
    root = Path(suite["checkpoint_root"])
    cases = suite["evaluation"]
    plan = [dict(name="table1_full", variant="full", task="main_vc", steps=10),
            dict(name="table2_full", variant="full", task="main_style", steps=10)]
    plan += [dict(name=f"table3_steps_{n}", variant="full", task="main_vc", steps=n)
             for n in suite.get("euler_steps", [1, 2, 5, 10, 20])]
    plan += [dict(name=f"table4_{variant}", variant=variant, task="main_style", steps=10)
             for variant in VARIANTS]
    for job in plan:
        job["checkpoint"] = str(root / job["variant"] / "best.pt")
        job["cases"] = cases[job["task"]]
        job["output"] = str(Path(suite["output_root"]) / job["name"])
    return plan


def evaluate_suite(suite, allow_smoke=False, overwrite=False, jobs=None):
    from .inference import convert_cases, load_checkpoint
    from .evaluation import evaluate_results
    plan = evaluation_plan(suite)
    if jobs:
        unknown = set(jobs) - {job["name"] for job in plan}
        if unknown:
            raise ValueError(f"Unknown jobs: {unknown}")
        plan = [job for job in plan if job["name"] in jobs]
    # Check all artifacts before a long evaluation starts.
    for job in plan:
        for key in ["checkpoint", "cases"]:
            if not Path(job[key]).is_file():
                raise FileNotFoundError(f"{job['name']}: missing {job[key]}")
    device = suite.get("device", "cpu")
    summaries = []
    for job in plan:
        model, config = load_checkpoint(job["checkpoint"], device, suite.get("runtime"), allow_smoke)
        expected = variant_config(json.loads(Path(suite["base_config"]).read_text()), job["variant"], "unused")
        if config.get("model", {}) != expected.get("model", {}) or config.get("data", {}) != expected.get("data", {}):
            raise ValueError(f"{job['name']}: checkpoint does not match its ablation config")
        results = convert_cases(model, job["cases"], job["output"], job["steps"], suite.get("seed", 42),
                                suite.get("warmup", 1), job["checkpoint"], overwrite,
                                config.get("smoke_test", False))
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        summary = evaluate_results(results, suite.get("metric_settings"), suite.get("metrics"), device, allow_smoke)
        summaries.append({"experiment": job["name"], "variant": job["variant"], "steps": job["steps"], **summary})
        # Persist completed rows, so a failed external metric does not erase earlier jobs.
        write_jsonl(Path(suite["output_root"]) / "completed.jsonl", summaries)
    return collect_summaries(suite)


def collect_summaries(suite):
    import csv
    rows = []
    for job in evaluation_plan(suite):
        path = Path(job["output"]) / "summary.json"
        if path.is_file():
            summary = json.loads(path.read_text())
            run = json.loads((path.parent / "run.json").read_text())
            rows.append({"experiment": job["name"], "variant": job["variant"], "steps": job["steps"],
                         "utterances": summary["utterances"], "smoke_test": summary["smoke_test"],
                         "wer_percent": summary.get("wer_percent"), "secs": summary.get("secs"),
                         "utmos": summary.get("utmos"), "corr": summary.get("corr"),
                         "rmse_hz": summary.get("rmse_hz"), "rtf": summary.get("rtf"),
                         "pitch_corr_count": summary["coverage"].get("corr"),
                         "pitch_rmse_count": summary["coverage"].get("rmse_hz"),
                         "acoustic_parameters": run["acoustic_parameters"]})
    root = Path(suite["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(root / "tables.jsonl", rows)
    with (root / "tables.csv").open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows
