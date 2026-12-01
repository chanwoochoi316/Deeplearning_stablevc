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

`ContentExtractor` (WavLM), `FrozenFACodecStyleExtractor`, and
`FrozenSpeakerVerificationModel`/`Vocoder` each ship with a small frozen
random-init fallback network of the right shape/frame-rate, so the full
model is runnable without the external checkpoints. To use the real
pretrained models, inject them before training/inference, e.g.:

```python
model.content_extractor.backbone.set_external_encoder(load_wavlm_large())
model.facodec_style.set_external_encoder(load_facodec_style())
model.timbre_extractor.speaker_verification.set_external_encoder(load_wavlm_tdcnn_sv())
model.vocoder.set_external_generator(load_hifigan())
```

Candidate sources (as cited in the paper): WavLM-large, Amphion's
[NaturalSpeech3 FACodec](https://github.com/open-mmlab/Amphion/tree/main/models/codec/ns3_codec),
the WavLM-TDCNN speaker-verification model used for the SECS metric, HiFi-GAN
(Kong et al. 2020).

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
