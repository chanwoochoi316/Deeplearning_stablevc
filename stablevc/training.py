"""Single-device training runner for the existing StableVC loss interface."""
from __future__ import annotations

import contextlib
import importlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import StableVCConfig
from .data import ReconstructionDataset, SyntheticDataset, read_manifest
from .model import StableVC


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def attach_pretrained(model, settings, device, load_centroids=True):
    """Only the three frozen encoders are needed for loss training, not vocoder.

    Optional factory returns callables named content/style/speaker. This allows
    framework owner to use tested upstream adapters without changing the runner.
    """
    factory = settings.get("factory")
    if factory:
        module, name = factory.split(":", 1)
        encoders = getattr(importlib.import_module(module), name)(
            config=model.config, device=str(device), settings=settings)
    else:
        from .pretrained import (load_facodec_style, load_wavlm_large,
                                 load_wavlm_tdcnn_sv, validate_hifigan_config)
        validate_hifigan_config(model.config, settings)
        root = settings.get("directory", "pretrained")
        encoders = {
            "content": load_wavlm_large(root, str(device)),
            "style": load_facodec_style(root, settings.get("amphion_repo_dir"), str(device)),
            "speaker": load_wavlm_tdcnn_sv(root, settings.get("unispeech_repo_dir"), str(device)),
        }
    # Run one short probe before attachment; catch upstream API/dimension/device
    # mismatches before launching a long training job.
    probe = torch.zeros(1, model.config.sample_rate, device=device)
    dimensions = {"content": model.config.content_ssl_dim,
                  "style": model.config.style_code_dim, "speaker": model.config.spk_embed_dim}
    with torch.no_grad():
        for name, width in dimensions.items():
            if isinstance(encoders[name], torch.nn.Module):
                encoders[name].to(device).eval().requires_grad_(False)
            output = encoders[name](probe)
            ndim = 2 if name == "speaker" else 3
            if (not isinstance(output, torch.Tensor) or output.ndim != ndim
                    or output.shape[0] != 1 or output.shape[-1] != width
                    or output.device != device or not torch.isfinite(output).all()):
                raise ValueError(f"Pretrained {name} must return a finite, device-local "
                                 f"{'(B,D)' if ndim == 2 else '(B,T,D)'} tensor with D={width}")
    def frozen_callable(encoder):
        # Keep external modules out of the trainable model tree so model.train()
        # cannot turn their dropout/BatchNorm on. Factory closures must also
        # put their captured models in eval mode before returning.
        def forward(waveform):
            return encoder(waveform)
        return forward
    model.content_extractor.backbone.set_external_encoder(frozen_callable(encoders["content"]))
    model.facodec_style.set_external_encoder(frozen_callable(encoders["style"]))
    model.timbre_extractor.speaker_verification.set_external_encoder(frozen_callable(encoders["speaker"]))
    if load_centroids:
        centroids = torch.load(settings["centroids"], map_location=device, weights_only=True)
        if not isinstance(centroids, torch.Tensor) or not torch.isfinite(centroids).all():
            raise ValueError("centroids must be a finite tensor saved with torch.save")
        model.content_extractor.quantizer.load_centroids(centroids)
        model.content_extractor.sync_embedding_to_centroids()


def make_datasets(config, model_config):
    data = config.get("data", {})
    seed = config.get("seed", 42)
    if config.get("smoke_test", False):
        speakers = {"synthetic_0": 0, "synthetic_1": 1}
        samples = round(data.get("crop_seconds", 0.2) * model_config.sample_rate)
        return (SyntheticDataset(8, samples, seed=seed),
                SyntheticDataset(4, samples, seed=seed + 1000), speakers, None)
    train_rows, val_rows = read_manifest(data["train_manifest"]), read_manifest(data["val_manifest"])
    if {r["audio"] for r in train_rows} & {r["audio"] for r in val_rows}:
        raise ValueError("Training/validation manifests contain overlapping audio paths")
    speakers = {s: i for i, s in enumerate(sorted({r["speaker"] for r in train_rows}))}
    # Reconstruction validation uses training speakers, but disjoint utterances.
    # Unseen-speaker/style evaluation is a separate conversion evaluation task.
    kwargs = dict(speaker_to_id=speakers, sample_rate=model_config.sample_rate,
                  crop_seconds=data.get("crop_seconds", 6.0),
                  reference_seconds=data.get("reference_seconds", 3.0),
                  n_references=data.get("n_references", 2), seed=seed)
    kwargs["reference_mode"] = data.get("reference_mode", "other")
    train = ReconstructionDataset(train_rows, **kwargs)
    val = ReconstructionDataset(val_rows, **{**kwargs, "seed": seed + 1000})
    return train, val, speakers, {"train": train_rows, "val": val_rows}


def make_loader(dataset, batch_size, workers, seed, epoch=0, start_batch=0, shuffle=False):
    generator = torch.Generator().manual_seed(seed + epoch)
    indices = (torch.randperm(len(dataset), generator=generator).tolist()
               if shuffle else list(range(len(dataset))))
    indices = indices[start_batch * batch_size:]
    return DataLoader(dataset, batch_size=batch_size, sampler=indices, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=generator)


def forward_batch(model, batch, device):
    return model(batch["source"].to(device, non_blocking=True),
                 batch["source_lengths"].to(device, non_blocking=True),
                 batch["reference"].to(device, non_blocking=True),
                 batch["speaker_ids"].to(device, non_blocking=True))


def autocast_context(device, precision):
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


@torch.no_grad()
def validate(model, loader, device, precision, max_batches, seed):
    state = rng_state()
    was_training = model.training
    seed_everything(seed)  # Fixed CFM noise/timesteps for comparable validation.
    model.eval()
    totals, count = {}, 0
    try:
        for i, batch in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            with autocast_context(device, precision):
                out = forward_batch(model, batch, device)
            size = batch["source"].shape[0]
            for key, value in out.items():
                if not torch.isfinite(value):
                    raise FloatingPointError(f"Non-finite validation {key}")
                totals[key] = totals.get(key, 0.0) + value.item() * size
            count += size
        if not count:
            raise ValueError("Validation loader has no batches")
        return {key: value / count for key, value in totals.items()}
    finally:
        model.train(was_training)
        restore_rng(state)


def train(config, resume=None):
    config = json.loads(json.dumps(config))
    options = config.get("training", {})
    seed = config.get("seed", 42)
    seed_everything(seed)
    device_name = options.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Runner supports CPU and CUDA; use CPU for local smoke tests")
    precision = options.get("precision", "fp32")
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16, or bf16")
    if precision != "fp32" and device.type != "cuda":
        raise ValueError("Mixed precision requires CUDA in this runner")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bf16; choose fp16 or fp32")
    batch_size = int(options.get("batch_size", 4))
    accumulation = int(options.get("gradient_accumulation_steps", 1))
    max_steps = int(options.get("max_steps", 800000))
    workers = int(options.get("num_workers", 0))
    log_every = int(options.get("log_every", 10))
    validate_every = int(options.get("validate_every", 1000))
    save_every = int(options.get("save_every", 1000))
    max_val_batches = int(options.get("max_val_batches", 0))
    warmup = int(options.get("warmup_steps", 0))
    grad_clip = float(options.get("grad_clip_norm", 1.0))
    learning_rate = float(options.get("learning_rate", 1e-4))
    weight_decay = float(options.get("weight_decay", 0.01))
    if (min(batch_size, accumulation, max_steps, log_every, validate_every, save_every) <= 0
            or min(workers, max_val_batches, warmup, grad_clip, weight_decay) < 0
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Invalid training sizes, intervals, or optimizer settings")
    model_config = StableVCConfig(**config.get("model", {}))
    if model_config.sample_rate != 16000 or model_config.hop_length != 320:
        raise ValueError("Current feature extractors require sample_rate=16000 and hop_length=320")
    smoke = config.get("smoke_test", False)
    if not smoke:
        if model_config.content_dim != model_config.content_ssl_dim:
            raise ValueError("Real training requires content_dim == content_ssl_dim for centroid embeddings")
        if not config.get("pretrained", {}).get("centroids"):
            raise ValueError("Real training requires pretrained.centroids; random K-means is not allowed")
    train_data, val_data, speakers, manifest_rows = make_datasets(config, model_config)
    if len(speakers) > model_config.n_speakers_for_grl:
        raise ValueError("model.n_speakers_for_grl is smaller than the training speaker count")
    model = StableVC(model_config).to(device)
    # Eq. 7 already multiplies L_GRL by lambda. Reverse with unit strength to
    # avoid multiplying the style encoder gradient by lambda a second time.
    model.style_grl.lambd = 1.0
    if not smoke:
        attach_pretrained(model, config["pretrained"], device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, 1.0) if warmup else 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    output_dir = Path(options.get("output_dir", "checkpoints/stablevc"))
    step, epoch, next_batch, best_loss = 0, 0, 0, float("inf")
    # Compare values affecting optimization and data when resuming. Runtime
    # controls (max_steps, intervals, workers, output_dir) may change.
    signature = {"architecture_version": 2, "model": config.get("model", {}), "data": config.get("data", {}),
                 "seed": seed, "smoke_test": smoke, "pretrained": config.get("pretrained", {}),
                 "batch_size": batch_size, "accumulation": accumulation, "lr": learning_rate,
                 "weight_decay": weight_decay, "warmup": warmup, "grad_clip": grad_clip,
                 "precision": precision, "manifest_rows": manifest_rows}
    if resume:
        # Only resume checkpoints you trust; these contain Python/NumPy RNG state.
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint["signature"] != signature or checkpoint["speaker_to_id"] != speakers:
            raise ValueError("Resume configuration/data differs from checkpoint; use the original setup")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        step, epoch, next_batch = checkpoint["step"], checkpoint["epoch"], checkpoint["next_batch"]
        best_loss = checkpoint["best_loss"]
        restore_rng(checkpoint["rng"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if not resume and (output_dir / "last.pt").exists():
        raise FileExistsError(f"{output_dir}/last.pt exists; use --resume or another output_dir")
    with (output_dir / "config.json").open("w") as handle:
        json.dump(config, handle, indent=2)
    with (output_dir / "speakers.json").open("w") as handle:
        json.dump(speakers, handle, indent=2, ensure_ascii=False)
    print(f"device={device}, precision={precision}, trainable_parameters={sum(p.numel() for p in trainable):,}")
    print(f"mode={'SMOKE ONLY: random encoders' if smoke else 'pretrained'}, "
          f"effective_batch_size={batch_size * accumulation}, resume_step={step}")
    val_loader = make_loader(val_data, batch_size, workers, seed + 1000)

    def log(split, metrics):
        row = {"step": step, "epoch": epoch, "split": split, **metrics}
        print(json.dumps(row), flush=True)
        with (output_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def save(path):
        atomic_save({"version": 2, "config": config, "signature": signature,
                     "speaker_to_id": speakers, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict(), "step": step, "epoch": epoch,
                     "next_batch": next_batch, "best_loss": best_loss, "rng": rng_state()}, path)

    model.train()
    while step < max_steps:
        train_data.epoch = epoch
        loader = make_loader(train_data, batch_size, workers, seed, epoch, next_batch, True)
        iterator = iter(loader)
        while step < max_steps:
            batches = list(itertools.islice(iterator, accumulation))
            if not batches:
                break
            optimizer.zero_grad(set_to_none=True)
            metrics = {}
            total_samples = sum(batch["source"].shape[0] for batch in batches)
            for batch in batches:
                weight = batch["source"].shape[0] / total_samples
                with autocast_context(device, precision):
                    out = forward_batch(model, batch, device)
                    loss = out["loss"] * weight
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}; resume last.pt")
                scaler.scale(loss).backward()
                for key, value in out.items():
                    metrics[key] = metrics.get(key, 0.0) + value.detach().item() * weight
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(trainable, grad_clip if grad_clip else float("inf"))
            scale_before = scaler.get_scale()
            if not torch.isfinite(norm) and not scaler.is_enabled():
                raise FloatingPointError(f"Non-finite gradient at step {step}; resume last.pt")
            used_lr = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            next_batch += len(batches)
            if scaler.get_scale() < scale_before:
                print(f"AMP overflow: skipped update, data batch={next_batch}", flush=True)
                continue
            scheduler.step()
            step += 1
            if step % log_every == 0 or step == 1:
                log("train", {**metrics, "lr": used_lr, "grad_norm": norm.item(),
                              "samples": total_samples})
            if step % validate_every == 0 or step == max_steps:
                validation = validate(model, val_loader, device, precision, max_val_batches, seed + 2000)
                log("val", validation)
                if validation["loss"] < best_loss:
                    best_loss = validation["loss"]
                    save(output_dir / "best.pt")
            if step % save_every == 0 or step == max_steps:
                save(output_dir / "last.pt")
                if options.get("keep_step_checkpoints", False):
                    save(output_dir / f"step_{step:08d}.pt")
        if step < max_steps:
            epoch += 1
            next_batch = 0
    print(f"Finished at optimizer step {step}. Checkpoint: {output_dir / 'last.pt'}")
    return output_dir / "last.pt"
