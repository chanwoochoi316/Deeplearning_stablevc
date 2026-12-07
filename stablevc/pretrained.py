"""Loaders that wire real pretrained checkpoints into the frozen stand-in
encoders (`stablevc/modules/*_extractor.py`, `vocoder.py`).

Fixed local path convention (see `scripts/download_pretrained.sh` and the
README "Pretrained setup" section) -- every teammate should end up with:

    pretrained/
      wavlm-large/              # HF snapshot of microsoft/wavlm-large
      facodec/                  # Amphion NaturalSpeech3 FACodec checkpoint
      wavlm_tdcnn_sv/           # UniSpeech WavLM-TDCNN speaker-verification checkpoint
      hifigan/                  # HiFi-GAN generator checkpoint + config

Two of the four (WavLM, FACodec) can be fetched straight from the Hugging
Face Hub by repo id. The other two (the WavLM-TDCNN speaker-verification
model and HiFi-GAN) are only distributed as raw checkpoints from their
original GitHub repos -- there is no official Hugging Face mirror for
either, so they must be downloaded by hand into the paths above (the
download script prints the exact repo URLs and expected filenames).

Each `load_*` function below returns a plain callable
`encoder_fn(waveform) -> tensor`, ready to pass to the corresponding
`set_external_encoder` / `set_external_generator` method, e.g.:

    model.content_extractor.backbone.set_external_encoder(load_wavlm_large())
    model.facodec_style.set_external_encoder(load_facodec_style())
    model.timbre_extractor.speaker_verification.set_external_encoder(load_wavlm_tdcnn_sv())
    model.vocoder.set_external_generator(load_hifigan())

Loading WavLM only needs `transformers`. The other three need their
upstream model-definition code (Amphion / UniSpeech / HiFi-GAN are not pip
packages), so those loaders accept an explicit `repo_dir` pointing at a
local clone and raise a clear, actionable error if it's missing -- they are
not silently skipped.
"""
from __future__ import annotations

import os
import sys
import importlib
import importlib.util
import types
import json
import math
from pathlib import Path

import torch

DEFAULT_PRETRAINED_DIR = Path(os.environ.get("STABLEVC_PRETRAINED_DIR", "pretrained"))


def _repo_package(alias, directory):
    """Namespace upstream repos to avoid their common 'models' name colliding."""
    package = types.ModuleType(alias)
    package.__path__ = [str(Path(directory).resolve())]
    sys.modules[alias] = package
    return alias


def validate_hifigan_config(config, settings):
    path = Path(settings.get("directory", "pretrained")) / "hifigan/config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Provide the vocoder config before training: {path}")
    h = json.loads(path.read_text())
    expected = {"sampling_rate": config.mel_sample_rate, "hop_size": config.mel_hop_length,
                "num_mels": config.n_mels, "n_fft": config.mel_n_fft,
                "win_size": config.mel_win_length, "fmin": config.mel_fmin,
                "fmax": config.mel_fmax}
    for name, value in expected.items():
        if h.get(name) != value:
            raise ValueError(f"HiFi-GAN {name}={h.get(name)} differs from training mel setting {value}")
    if config.mel_convention != "hifigan" or math.prod(h["upsample_rates"]) != config.mel_hop_length:
        raise ValueError("HiFi-GAN requires matching upsample factor and hifigan mel convention")
    return h


def _require_dir(path: Path, what: str, how_to_get_it: str):
    if not path.exists():
        raise FileNotFoundError(
            f"{what} not found at {path}.\n"
            f"Run `bash scripts/download_pretrained.sh` first, or get it manually:\n{how_to_get_it}"
        )


# ---------------------------------------------------------------------
# 1) WavLM (content extractor backbone) -- Hugging Face Hub
# ---------------------------------------------------------------------
def load_wavlm_large(pretrained_dir: Path | str = DEFAULT_PRETRAINED_DIR, device: str = "cpu"):
    try:
        from transformers import WavLMConfig, WavLMModel
    except ImportError as e:
        raise ImportError(
            "pip install transformers  # needed to load microsoft/wavlm-large"
        ) from e

    local_dir = Path(pretrained_dir) / "wavlm-large"
    source = str(local_dir) if local_dir.exists() else "microsoft/wavlm-large"
    # Transformers 4.44's from_pretrained path filters legacy weight_g/weight_v
    # before PyTorch's weight-norm migration hook can see them. Native strict
    # loading runs that hook and prevents frozen randomly initialized layers.
    model = WavLMModel(WavLMConfig.from_pretrained(source, token=False))
    binary = local_dir / "pytorch_model.bin"
    safe = local_dir / "model.safetensors"
    if binary.is_file():
        state = torch.load(binary, map_location="cpu", weights_only=True)
    elif safe.is_file():
        from safetensors.torch import load_file
        state = load_file(str(safe), device="cpu")
    else:
        from huggingface_hub import hf_hub_download
        binary = hf_hub_download("microsoft/wavlm-large", "pytorch_model.bin", token=False)
        state = torch.load(binary, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def encoder_fn(waveform: torch.Tensor) -> torch.Tensor:
        out = model(waveform.to(device))
        return out.last_hidden_state  # (B, T, 1024)

    return encoder_fn


# ---------------------------------------------------------------------
# 2) FACodec style subspace -- Amphion (HF Hub checkpoint + Amphion code)
# ---------------------------------------------------------------------
def load_facodec_style(pretrained_dir: Path | str = DEFAULT_PRETRAINED_DIR,
                        amphion_repo_dir: str | None = None, device: str = "cpu"):
    local_dir = Path(pretrained_dir) / "facodec"
    _require_dir(
        local_dir, "FACodec checkpoint",
        "https://github.com/open-mmlab/Amphion/tree/main/models/codec/ns3_codec "
        "(follow that repo's own instructions for the checkpoint + model class)",
    )
    amphion_repo_dir = amphion_repo_dir or os.environ.get("AMPHION_REPO_DIR")
    if not amphion_repo_dir or not Path(amphion_repo_dir).exists():
        raise FileNotFoundError(
            "FACodec has no standalone pip package: clone "
            "https://github.com/open-mmlab/Amphion and pass its path as "
            "`amphion_repo_dir=` (or set $AMPHION_REPO_DIR) so its ns3_codec "
            "model class can be imported."
        )
    alias = _repo_package("_stablevc_amphion", amphion_repo_dir)
    codec = importlib.import_module(alias + ".models.codec.ns3_codec")
    encoder = codec.FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    decoder = codec.FACodecDecoder(in_channels=256, upsample_initial_channel=1024,
        ngf=32, up_ratios=[5, 5, 4, 2], vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3,
        vq_dim=256, codebook_dim=8, codebook_size_prosody=10, codebook_size_content=10,
        codebook_size_residual=10, use_gr_x_timbre=True, use_gr_residual_f0=True,
        use_gr_residual_phone=True)
    for model, filename in [(encoder, "ns3_facodec_encoder.bin"), (decoder, "ns3_facodec_decoder.bin")]:
        model.load_state_dict(torch.load(local_dir / filename, map_location="cpu", weights_only=True))
        model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def encoder_fn(waveform: torch.Tensor) -> torch.Tensor:
        latent = encoder(waveform.to(device).unsqueeze(1))
        # Quantizer 0 is the prosody subspace; no need to run the waveform decoder.
        quantized, _, _, _ = decoder.quantizer[0](latent)
        return quantized.transpose(1, 2)  # (B, T, 256)

    return encoder_fn


# ---------------------------------------------------------------------
# 3) WavLM-TDCNN speaker verification (timbre prior v_p) -- UniSpeech
# ---------------------------------------------------------------------
def load_wavlm_tdcnn_sv(pretrained_dir: Path | str = DEFAULT_PRETRAINED_DIR,
                         unispeech_repo_dir: str | None = None, device: str = "cpu"):
    local_dir = Path(pretrained_dir) / "wavlm_tdcnn_sv"
    _require_dir(
        local_dir, "WavLM-TDCNN speaker-verification checkpoint",
        "https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification "
        "(download the WavLM-TDNN checkpoint listed in that repo's README)",
    )
    unispeech_repo_dir = unispeech_repo_dir or os.environ.get("UNISPEECH_REPO_DIR")
    if not unispeech_repo_dir or not Path(unispeech_repo_dir).exists():
        raise FileNotFoundError(
            "The WavLM-TDCNN SV model has no standalone pip package: clone "
            "https://github.com/microsoft/UniSpeech and pass the "
            "`downstreams/speaker_verification` path as `unispeech_repo_dir=` "
            "(or set $UNISPEECH_REPO_DIR) so its model class can be imported."
        )
    alias = _repo_package("_stablevc_unispeech", unispeech_repo_dir)
    ECAPA_TDNN_SMALL = importlib.import_module(alias + ".models.ecapa_tdnn").ECAPA_TDNN_SMALL

    ckpt_path = next(local_dir.glob("*.pt"), None) or next(local_dir.glob("*.pth"), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"No .pt/.pth checkpoint found under {local_dir}")

    model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = state_dict["model"] if "model" in state_dict else state_dict
    result = model.load_state_dict(state_dict, strict=False)
    # Upstream can omit the SSL backbone supplied separately, but the trained
    # speaker head must be present. Do not silently evaluate a random head.
    missing_head = [key for key in result.missing_keys if not key.startswith("feature_extract.")]
    if missing_head:
        raise ValueError(f"Speaker checkpoint missing head weights: {missing_head[:5]}")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def encoder_fn(waveform: torch.Tensor) -> torch.Tensor:
        emb = model(waveform.to(device))
        return torch.nn.functional.normalize(emb, dim=-1)  # (B, embed_dim)

    return encoder_fn


# ---------------------------------------------------------------------
# 4) HiFi-GAN vocoder -- jik876/hifi-gan (mel -> waveform)
# ---------------------------------------------------------------------
def load_hifigan(pretrained_dir: Path | str = DEFAULT_PRETRAINED_DIR,
                  hifigan_repo_dir: str | None = None, device: str = "cpu"):
    local_dir = Path(pretrained_dir) / "hifigan"
    _require_dir(
        local_dir, "HiFi-GAN checkpoint",
        "https://github.com/jik876/hifi-gan (download a generator checkpoint "
        "+ its matching config.json per that repo's README)",
    )
    hifigan_repo_dir = hifigan_repo_dir or os.environ.get("HIFIGAN_REPO_DIR")
    if not hifigan_repo_dir or not Path(hifigan_repo_dir).exists():
        raise FileNotFoundError(
            "HiFi-GAN has no standalone pip package: clone "
            "https://github.com/jik876/hifi-gan and pass its path as "
            "`hifigan_repo_dir=` (or set $HIFIGAN_REPO_DIR) so its Generator "
            "class + config can be imported."
        )
    # Original HiFi-GAN imports 'utils' absolutely. Bind just that module while
    # loading its Generator, then restore the caller's import namespace.
    root = Path(hifigan_repo_dir)
    previous_utils = sys.modules.get("utils")
    try:
        spec = importlib.util.spec_from_file_location("utils", root / "utils.py")
        utils = importlib.util.module_from_spec(spec)
        sys.modules["utils"] = utils
        spec.loader.exec_module(utils)
        spec = importlib.util.spec_from_file_location("_stablevc_hifigan_models", root / "models.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        Generator = module.Generator
    finally:
        if previous_utils is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_utils

    with open(local_dir / "config.json") as f:
        h = types.SimpleNamespace(**json.load(f))
    model = Generator(h).to(device).eval()
    ckpt_path = next(local_dir.glob("g_*"), None) or next(local_dir.glob("*.pt"), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"No generator checkpoint (g_*) found under {local_dir}")
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict["generator"])
    model.remove_weight_norm()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def generator_fn(mel: torch.Tensor) -> torch.Tensor:
        wav = model(mel.to(device).transpose(1, 2))
        return wav.squeeze(1)  # (B, T_wav)

    generator_fn.sample_rate = h.sampling_rate
    generator_fn.hop_length = h.hop_size

    return generator_fn


def load_all(model, pretrained_dir: Path | str = DEFAULT_PRETRAINED_DIR,
             amphion_repo_dir: str | None = None, unispeech_repo_dir: str | None = None,
             hifigan_repo_dir: str | None = None, device: str = "cpu"):
    """Convenience: wire all four pretrained encoders into a `StableVC` model."""
    model.content_extractor.backbone.set_external_encoder(
        load_wavlm_large(pretrained_dir, device)
    )
    model.facodec_style.set_external_encoder(
        load_facodec_style(pretrained_dir, amphion_repo_dir, device)
    )
    model.timbre_extractor.speaker_verification.set_external_encoder(
        load_wavlm_tdcnn_sv(pretrained_dir, unispeech_repo_dir, device)
    )
    model.vocoder.set_external_generator(
        load_hifigan(pretrained_dir, hifigan_repo_dir, device)
    )
    return model
