"""Memory-capped batch probes; never saves/changes a training checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from stablevc import StableVC, StableVCConfig
from stablevc.training import (attach_pretrained, autocast_context, forward_batch,
                               make_datasets, make_loader, seed_everything)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--memory-fraction", type=float, default=0.35)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--output", default="results/batch_probe.json")
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1 or min(args.batches) < 1 or args.iterations < 1:
        parser.error("Invalid memory fraction, batch size, or iteration count")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; select the physical GPU via CUDA_VISIBLE_DEVICES")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    device = torch.device("cuda:0")
    config = json.loads(Path(args.config).read_text())
    seed_everything(config.get("seed", 42))
    options = config["training"]
    c = StableVCConfig(**config.get("model", {}))
    data, _, _, _ = make_datasets(config, c)
    model = StableVC(c).to(device)
    model.style_grl.lambd = 1.0
    if not config.get("smoke_test", False):
        attach_pretrained(model, config["pretrained"], device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=options.get("learning_rate", 1e-4),
                                  weight_decay=options.get("weight_decay", 0.01))
    precision = options.get("precision", "fp32")
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")

    def once(batch):
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            out = forward_batch(model, batch, device)
        if not torch.isfinite(out["loss"]):
            raise FloatingPointError("Non-finite loss")
        scaler.scale(out["loss"]).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, options.get("grad_clip_norm", 1.0))
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient")
        scaler.step(optimizer)
        scaler.update()

    results = []
    model.train()
    for size in sorted(set(args.batches)):
        batch = next(iter(make_loader(data, size, 0, config.get("seed", 42))))
        if batch["source"].shape[0] != size:
            raise ValueError("Dataset too small for requested batch")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            once(batch)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(args.iterations):
                once(batch)
            torch.cuda.synchronize()
            seconds = (time.perf_counter() - started) / args.iterations
            row = {"batch_size": size, "status": "ok", "seconds_per_microbatch": seconds,
                   "samples_per_second": size / seconds,
                   "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                   "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2}
        except torch.cuda.OutOfMemoryError:
            row = {"batch_size": size, "status": "oom_within_probe_memory_cap"}
        results.append(row)
        print(json.dumps(row), flush=True)
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"precision": precision, "memory_fraction": args.memory_fraction,
        "note": "Timing includes other GPU workloads if present; not an isolated throughput benchmark",
        "results": results}, indent=2))


if __name__ == "__main__":
    main()
