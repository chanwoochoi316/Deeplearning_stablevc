# StableVC (unofficial re-implementation)

PyTorch re-implementation of the model architecture from:

> Jixun Yao, Yuguang Yang, Yu Pan, Ziqian Ning, Jiaohao Ye, Hongbin Zhou, Lei Xie.
> **StableVC: Style Controllable Zero-Shot Voice Conversion with Conditional Flow
> Matching.** AAAI 2025. [arXiv:2412.04724](https://arxiv.org/abs/2412.04724)

Built for the 26-2-DL "발표한 논문의 주요 실험 재현" assignment. This repo currently
implements the **architecture** (Figure 2 / Figure 3 / Eqs. 1-7) and a smoke
test that exercises a full training step and a full zero-shot conversion with
random weights; it does not yet include the training data pipeline or
pretrained checkpoints for the frozen sub-models.

## Setup

```bash
conda create -n stablevc python=3.10
conda activate stablevc
pip install -r requirements.txt
```

## Architecture -> code map

| Paper component | File | Notes |
|---|---|---|
| Content Extractor (frozen WavLM → K-means(1024) → dedup → centroid embedding) | `stablevc/modules/content_extractor.py` | `ContentExtractor` |
| Style Extractor (frozen FACodec style code → trainable Style Encoder) | `stablevc/modules/style_extractor.py` | `StyleEncoder` |
| GRL speaker classifier on style repr (`L_GRL`, Eq. 6) | `stablevc/modules/style_extractor.py` | `StyleSpeakerGRL` |
| Timbre (Mel Extractor `p` + frozen speaker-verification embedding `v_p`) | `stablevc/modules/timbre_extractor.py` | `TimbreExtractor` |
| Content Module (plain DiT blocks) | `stablevc/modules/duration.py` | `ContentModule` |
| Duration Module (`L_dur`, Eq. re-predicts run-length) | `stablevc/modules/duration.py` | `DurationModule` + `length_regulator` |
| DualAGC (dual attention, adaptive gate, Fig. 3 / Eq. 1) | `stablevc/modules/dualagc.py` | `DualAGCAttention`, `DualAGCBlock` |
| Flow Matching Module (Eqs. 2-5, `L_CFM`) | `stablevc/modules/flow_matching.py` | `FlowMatchingModule` |
| Vocoder (HiFi-GAN, independently trained) | `stablevc/modules/vocoder.py` | `Vocoder` |
| Overall loss `L = L_CFM + L_dur + λ·L_GRL` (Eq. 7) | `stablevc/losses.py` | `total_loss` |
| Top-level wiring (Fig. 2) | `stablevc/model.py` | `StableVC` |

## Frozen sub-models

`ContentExtractor` (WavLM), `FrozenFACodecStyleExtractor`,
`FrozenSpeakerVerificationModel` and `Vocoder` each ship with a small frozen
random-init fallback network of the right shape/frame-rate, so the full
model (and `tests/test_shapes.py` / `tests/test_gpu.py`) is runnable
without any external checkpoints. **This is the state of the repo right
now** -- the 4 real pretrained models below are not wired in yet.

### Pretrained setup (read this before training / real inference)

There are 4 frozen pretrained models, from 2 different sources -- **this is
not uniform**, so follow the table exactly:

| # | Model | Used for | Where it comes from | How to get it |
|---|---|---|---|---|
| 1 | WavLM-large | content extractor backbone | `microsoft/wavlm-large` | **Hugging Face Hub**, automatic |
| 2 | FACodec | style code extractor | Amphion [NaturalSpeech3 FACodec](https://github.com/open-mmlab/Amphion/tree/main/models/codec/ns3_codec) | **Hugging Face Hub**, best-effort automatic (verify the repo id against Amphion's own docs) -- also needs a local clone of the Amphion repo for its model code |
| 3 | WavLM-TDCNN | speaker-verification prior `v_p` | [microsoft/UniSpeech](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification) | **Manual download** (no HF mirror) -- also needs a local clone of that repo's `downstreams/speaker_verification` code |
| 4 | HiFi-GAN | vocoder (mel → waveform) | [jik876/hifi-gan](https://github.com/jik876/hifi-gan) | **Manual download** (no HF mirror) -- also needs a local clone of that repo's model code |

Steps:

```bash
pip install -r requirements-pretrained.txt   # transformers + huggingface_hub

# 1-2: auto-downloads into ./pretrained/{wavlm-large,facodec}/
# 3-4: prints the exact manual-download links/paths for the rest
bash scripts/download_pretrained.sh

# Clone the 3 upstream repos whose *model code* (not just weights) is needed,
# and point these at them:
export AMPHION_REPO_DIR=/path/to/Amphion
export UNISPEECH_REPO_DIR=/path/to/UniSpeech/downstreams/speaker_verification
export HIFIGAN_REPO_DIR=/path/to/hifi-gan

# download the WavLM-TDCNN checkpoint from the UniSpeech link above into
#   pretrained/wavlm_tdcnn_sv/*.pt
# and a HiFi-GAN generator checkpoint + config.json from the jik876 link into
#   pretrained/hifigan/{g_*, config.json}
```

Then, in code:

```python
from stablevc import StableVC, StableVCConfig
from stablevc.pretrained import load_all

model = StableVC(StableVCConfig())
load_all(model)  # wires in all 4; raises a clear error naming whichever is missing
```

Or wire them in individually (same functions `load_all` calls):

```python
from stablevc.pretrained import load_wavlm_large, load_facodec_style, load_wavlm_tdcnn_sv, load_hifigan

model.content_extractor.backbone.set_external_encoder(load_wavlm_large())
model.facodec_style.set_external_encoder(load_facodec_style())
model.timbre_extractor.speaker_verification.set_external_encoder(load_wavlm_tdcnn_sv())
model.vocoder.set_external_generator(load_hifigan())
```

All local paths default to `./pretrained/` (override with the
`STABLEVC_PRETRAINED_DIR` env var or the `pretrained_dir=` kwarg), so every
teammate can use the same commands/paths regardless of machine.

## Known, documented deviation from the paper's literal notation

Eq. (1)'s timbre-attention key is written `v_p ⊕ p̄_k`, with `⊕` described in
the text as concatenation. Taken as a feature-dim concat this breaks the Q·K
dot product's shape (Q's dimension stays `d` but K would become `2d`); taken
as a time-dim concat it leaves a value (`p_v`) row missing for the extra
`v_p` key slot. We implement the shape-consistent reading that matches the
paper's stated *intent* ("vp ... guiding the timbre attention to capture
timbre-related information", "strong timbre prior ... to ensure the
stability of timbre ... modeling"): `v_p` is projected to the key dimension
and **added** as a bias to every per-frame mel key before the dot product
(see `DualAGCAttention` in `stablevc/modules/dualagc.py`). This should be
called out in the report if the reproduced numbers are compared directly
against Table 1/2.

## Smoke test

```bash
PYTHONPATH=. python tests/test_shapes.py
```

Runs one training step (checks `L_CFM`, `L_dur`, `L_GRL`, and the combined
loss are finite and that `.backward()` succeeds) and one zero-shot
`convert()` call, with small dims and the frozen random fallback encoders
(not real speech, not real pretrained weights) -- i.e. this validates the
module wiring/shapes, not conversion quality.

## What's left for the full experiment reproduction

- [ ] Wire in real pretrained WavLM / FACodec / speaker-verification / HiFi-GAN checkpoints.
- [ ] LibriLight training subset + dataloader (>5s utterances, DNSMOS-filtered).
- [ ] Training loop / checkpointing (`scripts/train.py`).
- [ ] Reproduce Table 1 (zero-shot VC: nMOS/sMOS-p/UTMOS/WER/SECS/RTF) and
      Table 2 (zero-shot style transfer: Corr/RMSE/UTMOS/WER/SECS) on
      VCTK (timbre prompts) + ESD (style prompts).
