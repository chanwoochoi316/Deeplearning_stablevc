# StableVC (unofficial re-implementation)

PyTorch re-implementation of the model architecture from:

> Jixun Yao, Yuguang Yang, Yu Pan, Ziqian Ning, Jiaohao Ye, Hongbin Zhou, Lei Xie.
> **StableVC: Style Controllable Zero-Shot Voice Conversion with Conditional Flow
> Matching.** AAAI 2025. [arXiv:2412.04724](https://arxiv.org/abs/2412.04724)

Built for the 26-2-DL "발표한 논문의 주요 실험 재현" assignment. This repo currently
implements the **architecture** (Figure 2 / Figure 3 / Eqs. 1-7), an audio
data pipeline, checkpoint resume, and main/ablation experiment runners with
objective metrics and blinded listening packs. Real datasets, checkpoints,
and upstream dependencies must be provided. Random-weight smoke tests are
available separately and do not demonstrate conversion quality.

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
without any external checkpoints. Real training/inference commands explicitly
attach pretrained encoders and reject missing inputs; only smoke mode uses
the random stand-ins.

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
`v_p` key slot. We use `qk_norm(W_k p + W_v vp)` as an explicit practical
fusion choice. Normalization happens **after** the prior is added; the old
`qk_norm(W_k p) + W_v vp` implementation canceled vp under softmax and has
been corrected. The current choice is not literal concatenation and should
be documented when comparing results against the paper.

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

- [ ] Verify real pretrained WavLM / FACodec / speaker-verification adapters and checkpoints; prepare HiFi-GAN for conversion.
- [ ] Prepare the LibriLight training subset and DNSMOS filtering.
- [x] Audio manifest preparation and same-speaker reference dataloader.
- [x] Training / validation / gradient accumulation / checkpoint resume (`scripts/train.py`).
- [x] Main Table 1/2 + Euler Table 3 + component Table 4 execution and metric code.
- [x] Blinded listening packs and human-score aggregation.
- [ ] Reproduce Table 1 (zero-shot VC: nMOS/sMOS-p/UTMOS/WER/SECS/RTF) and
      Table 2 (zero-shot style transfer: Corr/RMSE/UTMOS/WER/SECS) on
      VCTK (timbre prompts) + ESD (style prompts).

## 학습 코드 사용법

추가한 코드는 현재 `StableVC.forward()`가 반환하는 `loss`, `l_cfm`,
`l_dur`, `l_grl`로 모델을 학습한다. 실험 경로의 prior·mel 정렬 수정과 ablation 옵션은
아래 ‘Main 및 ablation 실험’에 설명한다.
실행 명령의 상대 경로는 모두 프로젝트 루트를 기준으로 한다.

| 파일 | 역할 |
|---|---|
| `stablevc/data.py` | 오디오 로딩, mono/16kHz 변환, crop, 같은 화자의 다른 reference 선택 |
| `stablevc/training.py` | AdamW, gradient accumulation, AMP, 검증, 로그, 저장·재개 |
| `scripts/prepare_manifest.py` | 폴더에서 train/validation JSONL 생성 |
| `scripts/fit_kmeans.py` | 학습 음성의 WavLM 특징으로 content centroid fitting |
| `scripts/train.py` | 학습 CLI |
| `configs/smoke.json` | 다운로드 없이 실행하는 작은 CPU 학습 테스트 |
| `configs/train.json` | 실제 음성 학습 설정 예시 |
| `tests/test_training.py` | 실제 오디오 처리 및 중단·재개 통합 테스트 |

### 1. 먼저 학습 코드가 돌아가는지 확인

```bash
pip install -r requirements.txt
python scripts/train.py --config configs/smoke.json
```

랜덤 음성과 랜덤 대체 특징 추출기로 optimizer update 4회를 실행한다.
데이터나 체크포인트 다운로드가 필요 없으며 음성 품질을 평가하는 실행은 아니다.
기본 출력은 `checkpoints/smoke/`다. 같은 디렉터리에서 처음부터 다시 실행하려면
새 `--output-dir checkpoints/smoke-new`를 지정하거나 `--resume`을 사용한다.

```bash
# 기존 4 step 체크포인트에서 총 8 step까지 계속 학습
python scripts/train.py --config configs/smoke.json \
  --resume checkpoints/smoke/last.pt --max-steps 8

# 통합 테스트
python -m unittest tests.test_training
```

### 2. 실제 음성 데이터 준비

WAV/FLAC 파일을 화자별로 정리한다. LibriLight의 `speaker/chapter/file.flac`
형태도 같은 방식으로 처리된다.

```text
data/audio/
  speaker_001/
    utterance_001.wav
    utterance_002.wav
    ...
  speaker_002/
    ...
```

```bash
python scripts/prepare_manifest.py \
  --audio-root data/audio \
  --output-dir data/manifests \
  --speaker-depth 0 --min-seconds 6 --n-references 2
```

기본값에서는 화자별로 6초 이상인 파일이 최소 6개 필요하다. Train과 validation에
각각 source 1개 + 서로 다른 reference 2개가 있어야 하기 때문이다. 부족한 화자는
건너뛰며, validation 비율은 `--val-fraction`으로 조절한다. 작은 데이터에서는 최소
발화 수를 지키기 위해 실제 validation 비율이 지정값보다 커질 수 있다.
이 스크립트는 길이와 읽기 가능 여부만 검사한다. 논문의 DNSMOS 필터링은 별도다.

직접 manifest를 작성해도 된다. 한 줄에 다음과 같은 JSON 객체를 기록한다.
`audio`는 절대 경로 또는 **manifest 파일 위치 기준** 상대 경로이고,
`speaker`는 두 split에서 같은 의미를 갖는 문자열 ID다.

```json
{"audio": "/path/to/speaker_001/utterance_001.wav", "speaker": "speaker_001"}
```

학습 배치 구성:

- Source: 6초 crop. Content/style 추출 및 정답 mel 계산에 사용한다.
- Reference: source와 같은 화자의 다른 발화 2개에서 각각 3초 crop을 추출한다.
  `(B, R, samples)`로 전달해 reference별 mel을 독립 추출한 뒤 시간축으로 결합한다.
  Speaker embedding은 reference별 추출 후 평균·정규화한다.
- 화자 라벨: source 화자 ID를 GRL classifier의 정답으로 사용한다.
- 현재 모델의 reference/style padding mask 미전달을 피하기 위해 고정 길이를 사용한다.
  짧은 파일은 반복하거나 패딩하지 않고 오류를 낸다. Crop 길이를 바꾸면 manifest의
  `--min-seconds`도 `max(crop_seconds, reference_seconds)` 이상으로 맞춘다.
- Validation은 같은 학습 화자의 **겹치지 않는 발화들**로 reconstruction loss를 측정한다.
  미지의 화자·스타일에 대한 zero-shot 평가는 별도의 변환 평가다.

### 3. 사전학습 모델과 K-means 준비

실제 모드인 `configs/train.json`에서는 랜덤 특징 추출기를 허용하지 않는다.
필요한 입력은 frozen WavLM, FACodec의 **양자화된 style 표현**,
speaker-verification encoder, 그리고 WavLM 특징으로 학습한 K-means centroid다.
Vocoder의 가중치는 loss 계산에 사용하지 않지만, 기본 loader는 **학습 전에 vocoder
config를 읽어 mel 규격이 맞는지 확인**한다. 변환과 preflight에는 가중치도 필요하다.

기존 `stablevc/pretrained.py`의 loader가 기본 연결 경로다. 위의 Pretrained setup에
따라 모델 코드·체크포인트를 준비해야 한다. FACodec loader는 공식 V1 encoder와
decoder checkpoint를 로드하고 prosody quantizer의 출력 embedding을 사용한다.
기존의 존재하지 않는 `from_pretrained()` / `extract_style_code()` 호출은 제거했다.
**실제 체크포인트를 사용한 실행 검증은 사용 환경의 preflight로 해야 한다.**
시작 시 1초 입력 probe로 shape/device를 확인하며,
연결 실패 시 랜덤 모델로 대체하지 않고 종료한다.

Centroid는 학습 manifest만 사용해 다음 명령으로 만들 수 있다. 먼저 실제 WavLM
체크포인트/adapter를 준비한다. 아래 작업에는 vocoder가 필요 없다.

```bash
pip install -r requirements-pretrained.txt
python scripts/fit_kmeans.py --config configs/train.json --device cuda
```

학습 발화에서 최대 10,000개를 seed에 따라 선택하고, 각각 6초 crop에서 최대
200 frame의 WavLM 특징을 샘플링해 MiniBatchKMeans로 fit한다. 메모리에 전체
corpus의 특징을 쌓지 않는다. `--max-utterances 0`은 모든 학습 발화 사용,
`--frames-per-utterance`와 `--batch-frames`는 샘플 수/메모리 설정이다.
이 샘플링 설정은 구현의 실용적인 기본값이며 논문에 명시된 fitting 설정은 아니다.
동일한 content factory를 사용하면 fitting과 학습의 특징 추출 경로도 같아진다.
기존 centroid는 `--overwrite` 없이는 덮어쓰지 않는다.
Validation 음성은 fitting에 사용하지 않으며, 설정 metadata도 centroid 옆 JSON에 저장한다.

이미 학습한 K-means가 있다면 다음 tensor 형식으로 저장해도 된다.

```python
# 실제 WavLM 특징으로 fit한 결과. 랜덤 tensor를 만들면 안 된다.
torch.save(torch.as_tensor(kmeans.cluster_centers_, dtype=torch.float32),
           "pretrained/kmeans/centroids.pt")
```

기본 형상은 `(1024, 1024)`다. `configs/train.json`에서는 `content_dim=1024`로
지정해 centroid를 frozen content embedding에 직접 복사한다. 이후 기존 모델의
`content_in_proj`가 hidden width로 투영한다. WavLM의 특징 layer와 정규화 방식은
K-means fitting 때와 학습 때 동일해야 한다. `n_speakers_for_grl`은 학습 화자 수
이상으로 설정한다.

기존 loader 대신 검증된 별도 adapter를 연결하려면 설정에 factory를 추가한다.

```json
"pretrained": {
  "factory": "my_adapters:build_encoders",
  "centroids": "pretrained/kmeans/centroids.pt"
}
```

프로젝트 루트의 `my_adapters.py`에서 다음 계약을 구현한다.

```python
def build_encoders(config, device, settings):
    # 모델을 device로 이동하고 eval(), requires_grad_(False)를 설정한다.
    # 아래 callable들은 입력 device에서 출력을 반환해야 한다.
    return {
        "content": content_fn,  # (B, samples) -> (B, frames, content_ssl_dim)
        "style": style_fn,      # (B, samples) -> (B, frames, style_code_dim)
        "speaker": speaker_fn,  # (B, samples) -> (B, spk_embed_dim)
    }
```

### 4. 실제 학습 시작

```bash
pip install -r requirements-pretrained.txt
python scripts/train.py --config configs/train.json --device cuda
```

`configs/train.json`에서 데이터/centroid 경로와 모델 차원을 실제 환경에 맞춘다.
`AMPHION_REPO_DIR`, `UNISPEECH_REPO_DIR`는 기존 loader를 사용할 때 필요하다.

주요 설정:

| 설정 | 기본 예시 / 의미 |
|---|---|
| `batch_size` | 4, GPU에 한 번에 넣는 음성 수 |
| `gradient_accumulation_steps` | 32, gradient를 모아 optimizer update |
| `max_steps` | 800000, epoch 수가 아닌 **optimizer update 총횟수** |
| `learning_rate` | 0.0001, AdamW |
| `weight_decay` | 0.01, 구현 기본값이며 논문에서 명시한 수치는 아님 |
| `warmup_steps` | 0, 논문 기본 LR에 맞춰 warmup 없이 일정하게 사용 |
| `precision` | `fp32`; CUDA에서는 `fp16` 또는 지원 장비의 `bf16`도 가능 |
| `grad_clip_norm` | 1.0, gradient clipping; 0이면 비활성화 |
| `validate_every` / `save_every` | 1000 update마다 검증 / 저장 |
| `max_val_batches` | 100, 검증 비용 제한; 0이면 전체 validation |
| `num_workers` | 4, DataLoader worker 수 |

이 runner는 **단일 GPU 또는 CPU**용이며 `torchrun`/DDP를 구현하지 않는다.
일반적인 update의 유효 batch는 `batch_size × gradient_accumulation_steps`로,
예시에서는 128이다. Epoch 끝에는 남은 microbatch만으로 작은 update를 하며,
로그의 `samples`로 실제 수를 확인할 수 있다. 논문의 8-GPU 학습과 처리 속도까지
같은 설정은 아니다. 메모리가 부족하면 batch size를 줄이고 accumulation을 늘린다.

학습 시 `L_CFM + L_dur + 0.1 * L_GRL`을 사용한다. 기존 모듈의 GRL reversal
계수에도 0.1이 들어 있으므로, runner에서만 reversal 계수를 1.0으로 설정해
0.1이 두 번 적용되지 않게 했다. DualAGC prior 수정은 모든 새 실험에 공통 적용된다.
CFM 학습에서는 임의 timestep 하나에서 vector field를 예측하며, Euler sampling은
돌리지 않는다. Frozen extractor와 vocoder는 optimizer 갱신 대상에서 제외된다.

### 5. 로그 확인과 재개

출력 디렉터리에는 다음 파일이 저장된다.

- `last.pt`: 최근 정기 저장 시점 및 정상 종료 시점의 체크포인트.
- `best.pt`: 검증 total loss가 가장 낮은 체크포인트.
- `metrics.jsonl`: step별 train/validation 손실, 학습률, gradient norm.
- `config.json`, `speakers.json`: 실행 설정과 화자 ID 매핑.
- `step_XXXXXXXX.pt`: `keep_step_checkpoints=true`인 경우 추가 저장.

```bash
python scripts/train.py --config configs/train.json \
  --resume checkpoints/stablevc/last.pt

# max-steps는 추가 횟수가 아닌 재개 후 도달할 총 update 수
python scripts/train.py --config configs/train.json \
  --resume checkpoints/stablevc/last.pt --max-steps 900000
```

체크포인트에는 모델, optimizer, scheduler, AMP scaler, epoch 내 다음 배치 위치,
난수 상태를 저장한다. 같은 설정에서 저장된 시점부터 재개하며, 정기 저장 사이의
미저장 update는 다시 실행한다. 모델·데이터·batch/accumulation·optimizer 설정을
바꾼 재개는 거부한다. 출력 위치, 장치, worker 수, 로그/검증/저장 주기, 총 step 수는
변경할 수 있다. 실제 모드 재개에는 원래의 frozen 모델 파일/adapter가 계속 필요하다.
GPU의 연산별 비결정성 때문에 CPU 테스트처럼 bit 단위 동일성을 보장하지는 않는다.

학습 완료 후 추론에서 사용할 때는 저장된 **model 설정**으로 모델을 생성하고
`checkpoint["model"]`을 `load_state_dict()`한다. 변환을 위해 frozen encoder와 실제
vocoder를 다시 연결해야 하며, 이때도 학습과 같은 특징 추출 방식을 사용한다.
새 inference loader는 체크포인트 안의 centroid/embedding을 그대로 사용한다.
`best.pt`가 낮은 reconstruction loss를 뜻할 뿐, 논문의 WER/SECS/UTMOS를
재현했다는 뜻은 아니다.

## Main 및 ablation 실험: 실행 순서

실험용 CLI는 `scripts/experiments.py`, 실행 계획은 `configs/experiments.json`이다.
각 명령은 프로젝트 루트에서 실행한다. 실제 데이터·사전학습 가중치는 저장소에 포함하지 않는다.

### A. 다운로드 없이 전체 경로 확인

```bash
pip install -r requirements.txt
pip install librosa
python scripts/experiments.py smoke --output-dir results/smoke-experiments
```

작은 랜덤 모델 5개를 각각 2 update 학습하고, main 2개·Euler 5개·구성 요소 ablation
5개, 총 12개 작업의 WAV 생성·pitch/RTF 계산·CSV 저장을 실행한다.
출력은 `results/smoke-experiments/evaluation/tables.csv`다. 모든 결과에
`smoke_test=true`가 표시되며 WER/SECS/UTMOS의 실험 결과로 사용할 수 없다.
기존 출력이 있으면 다른 디렉터리를 지정한다.

### B. 실제 모델과 mel 규격 확인

```bash
pip install -r requirements.txt -r requirements-eval.txt
bash scripts/download_pretrained.sh
```

WavLM/FACodec 외에 UniSpeech speaker-verification과 HiFi-GAN 가중치 및 upstream
코드를 위의 Pretrained setup에 따라 준비한다. UniSpeech의 s3prl/fairseq 환경과
SpeechMOS의 의존성은 각 upstream 설치 지침을 따라야 한다. 시스템별 환경 충돌이
있으면 기존의 `pretrained.factory` / `vocoder_factory` 계약으로 adapter를 교체할 수 있다.
ASR와 UTMOS는 최초 평가 시 모델을 다운로드할 수 있으므로 미리 preflight한다.

이번 실험 기본 설정은 보편적인 HiFi-GAN V1 규격에 맞춰 **입력 16kHz, 출력 22.05kHz,
mel hop 256, FFT/window 1024, 80 mel, fmax 8000**을 사용한다.
WavLM content hop 320과 mel hop 256은 독립이다. 학습 시 token run-length의 누적
경계를 target mel 길이로 변환하므로 duration 정답·생성 길이도 acoustic frame 단위다.
Mel frontend는 HiFi-GAN의 Slaney filterbank, reflect padding, magnitude/log 방식을 따른다.
다른 vocoder를 사용하려면 학습 **전**에 `model.mel_*` 설정을 그 vocoder와 맞춘다.
`config.json`의 규격 또는 upsampling 배수가 다르면 실행을 중단한다.

```bash
# 학습 데이터 manifest 준비와 pretrained 모델 설치를 마친 후
python scripts/fit_kmeans.py --config configs/train.json --device cuda

# 실제 데이터 1개로 frozen encoder, loss/backward, mel→vocoder를 점검
python scripts/experiments.py preflight --config configs/train.json --device cuda \
  --metric-settings configs/metric_settings.json
```

Preflight는 `results/preflight/report.json`, `source.wav`, `vocoder_reconstruction.wav`를
저장한다. 두 WAV를 들어 vocoder가 정답 mel을 음성으로 복원하는지도 확인한다.
숫자/shape 검증만으로 음질을 보장하지는 않는다.

FACodec의 공식 prosody quantizer와 실제 checkpoint 이름에 맞춰 loader를 수정했고,
Amphion·UniSpeech·HiFi-GAN의 공통 `models` 모듈명 충돌도 피하도록 했다.
Speaker prior는 softmax 상쇄를 방지하도록 수정했다. **이전 version 1 체크포인트는
새 실험에서 거부되며 새로 학습해야 한다.** 기존 클래스의 기본 hidden width 등을
사용하는 비공식 재구현이므로 논문과 동일한 parameter 수/점수까지 보장하는 설정은 아니다.

### C. 고정된 평가 목록 준비

Source 음성에는 정답 텍스트가 필요하다. Source/timbre에는 VCTK, style에는 ESD 등
학습에 포함되지 않은 화자의 음성을 준비한다. 아래 스크립트로 폴더를 catalog로 만들 수 있다.

```bash
# 예: VCTK source. speaker 목록은 실제 사용할 화자로 바꾼다.
python scripts/build_eval_catalog.py \
  --audio-root /datasets/VCTK/wav48_silence_trimmed \
  --transcripts-root /datasets/VCTK/txt --mic-suffix _mic1 \
  --speaker-prefix vctk: --speakers p300 --require-text \
  --output data/eval/sources.jsonl

# timbre용으로 미리 선택한 20명의 폴더가 들어 있는 root 예시
python scripts/build_eval_catalog.py --audio-root /datasets/timbre_selected \
  --speaker-prefix vctk: --mic-suffix _mic1 --output data/eval/timbres.jsonl

# ESD의 speaker/emotion/split/file.wav 형태. 화자 1명의 5개 감정에서 각 2개 선택 예시
python scripts/build_eval_catalog.py --audio-root /datasets/ESD \
  --speaker-prefix esd: --speakers ENGLISH_SPEAKER_ID --style-depth 1 --max-per-group 2 \
  --output data/eval/styles.jsonl
```

성별 10명씩·감정 강도가 높은 prompt 선정은 사람이 수행한다. `--max-per-group`은
감정 강도를 판단하지 않으며, 직접 선정한 파일 목록은 `--allowlist selected.txt`로
지정한다. 영어 ASR 기본 모델로 평가하므로 영어 음성을 선택한다. 특히 ESD는 영어/중국어
화자가 있으므로 `ENGLISH_SPEAKER_ID`를 보유 corpus의 **영어 화자 ID**로 바꾼다.
세 catalog를 직접 작성해도 된다. 각 행은 다음 스키마를 따른다.

```json
{"audio": "/absolute/source.wav", "speaker": "vctk:p300", "text": "Ground truth words"}
{"audio": "/absolute/timbre.wav", "speaker": "vctk:p225"}
{"audio": "/absolute/style.wav", "speaker": "esd:english_speaker", "style": "Happy"}
```

```bash
python scripts/experiments.py prepare \
  --sources data/eval/sources.jsonl --timbres data/eval/timbres.jsonl \
  --styles data/eval/styles.jsonl --training-manifest data/manifests/train.jsonl \
  --samples 200 --n-references 2 --output-dir data/eval
```

동일 화자에는 catalog 전체에서 같은 전역 ID를 사용한다. Script는 학습/evaluation의
화자 ID 및 파일 중복을 검사한다. 잘못 붙인 화자 ID까지 자동으로 알아내지는 못한다.
Timbre 화자별 reference는 최소 2개 필요하다. 20 timbre 화자와 10 style prompt를
제공하면 기본 200개에서 그 조합을 모두 사용하고 source를 seed에 따라 선택한다.
`main_vc.jsonl`에서는 source 자신을 style prompt로, `main_style.jsonl`에서는 별도
화자의 style prompt를 사용한다. Style transfer의 source/style/timbre 화자는 서로 다르다.
이 목록을 모든 모델·Euler 설정에 공통 사용한다.

### D. Full 모델과 네 가지 ablation 학습

```bash
# 실제 실행할 checkpoint/case/output 경로를 먼저 확인
python scripts/experiments.py plan --config configs/experiments.json

# Full 모델부터 학습
python scripts/experiments.py train --config configs/experiments.json --variants full

# 구성 요소 ablation: 각각 독립적으로 처음부터 학습
python scripts/experiments.py train --config configs/experiments.json \
  --variants no_prior_multi no_gate no_grl no_duration

# 중단된 학습 재개; 이미 완료된 변형은 optimizer update를 추가하지 않음
python scripts/experiments.py train --config configs/experiments.json --resume
```

`--variants`를 생략하면 5개 모델을 순서대로 학습한다. 각 변형의 설정은
`checkpoints/experiments/configs/`, 가중치는 `checkpoints/experiments/<variant>/`에
저장된다. 기본 800K update는 **모델별 횟수**다. 작은 장비/과제용 실험에서는
`configs/train.json`의 batch/step 수를 정한 뒤 모든 변형에 같은 예산을 적용한다.

| 이름 | 논문 비교 | 실제 변경 |
|---|---|---|
| `full` | StableVC | 모든 기능 사용 |
| `no_prior_multi` | w/o vp&multi | timbre prior 비활성화, 학습 reference는 crop한 source 자체 하나 |
| `no_gate` | w/o α | style attention의 배율을 1로 고정; style branch 자체를 제거하지 않음 |
| `no_grl` | w/o L_GRL | GRL loss 비활성화 |
| `no_duration` | w/o dur | dedup과 duration 예측/손실 제거; 원래 frame content를 mel 길이로 정렬 |

Euler step 실험은 full 체크포인트 하나를 재사용한다. 구성 요소 ablation은
full 체크포인트의 옵션만 바꿔 평가하는 방식이 아니라 각각 재학습한다.
`configs/train.json`으로 별도 학습한 기존 full 모델을 사용하려면 suite의
`checkpoint_root/full/best.pt` 배치와 base config가 일치하도록 맞춘다.

### E. Main + 모든 ablation 실행

```bash
python scripts/experiments.py run --config configs/experiments.json
```

이 명령은 각 변형의 `best.pt`를 읽어 12개 작업을 실행한다.

- Table 1: full의 zero-shot VC, 10 Euler steps.
- Table 2: full의 zero-shot style transfer, 10 steps.
- Table 3: 같은 full 모델·VC 목록·초기 noise seed로 1/2/5/10/20 steps 비교.
- Table 4: full과 네 ablation의 style transfer 비교.

작업별 `results/stablevc/<job>/`에 생성 WAV, `results.jsonl`, `scores.jsonl`,
`summary.json`, `run.json`이 생긴다. 통합 표는 `results/stablevc/tables.csv`다.
`run.json`은 checkpoint/case hash, model 설정, 장치, Torch 버전과 timing scope를 기록한다.
이미 출력이 있으면 덮어쓰지 않으며, 명시적으로 재실행하려면 `--overwrite`를 사용한다.
일부만 실행하려면 `--jobs table1_full table2_full`처럼 지정한다. 중간 실패 후에는
미완료 job만 지정해 실행하거나 같은 결과에 `score`를 다시 실행할 수 있다.

```bash
# 한 모델만 수동 변환
python scripts/experiments.py convert \
  --checkpoint checkpoints/experiments/full/best.pt --cases data/eval/main_vc.jsonl \
  --output-dir results/manual --device cuda --steps 10

# 생성 음성은 재사용하고 metric 계산만 재실행
python scripts/experiments.py score --results results/manual/results.jsonl \
  --settings configs/metric_settings.json --device cuda

# 개별 job의 결과를 모아 CSV 재생성
python scripts/experiments.py collect --config configs/experiments.json
```

Checkpoint 안의 centroid와 모델 설정을 복원하며, frozen encoder/vocoder는 실제 가중치를
다시 연결한다. 경로가 바뀌면 suite의 `runtime` 객체나 `convert --runtime runtime.json`에
`directory`, `factory`, `vocoder_factory`, upstream repo 경로를 지정할 수 있다.
Vocoder factory는 `factory(config, device, settings) -> callable(mel)` 계약이며,
callable은 `(B, frames, n_mels)`를 받아 `(B, frames * mel_hop_length)` waveform을
반환해야 한다. 출력 샘플레이트는 `config.mel_sample_rate`다.

### F. Metric 및 baseline 비교

| 출력 | 계산 방식 |
|---|---|
| `wer_percent` | HuBERT CTC 인식 결과와 source 정답 텍스트의 corpus WER × 100 |
| `secs` | WavLM speaker-verification embedding과 timbre reference 평균 embedding의 cosine |
| `utmos` | SpeechMOS `utmos22_strong`, utterance 평균 |
| `corr`, `rmse_hz` | 생성/style prompt의 pYIN F0, voiced frame에 Hz DTW를 적용한 뒤 utterance 평균 |
| `rtf` | 디스크 I/O를 제외한 특징 추출~vocoder 전체 시간 합 / 생성 음성 길이 합 |

F0를 얻을 수 없거나 상수 pitch인 경우 해당 값은 `null`로 기록하며, 유효 표본 수를
함께 저장한다. 임의로 0으로 바꾸지 않는다. F0 추출기·DTW 세부 설정은 논문에 모두
명시되어 있지 않아 위의 구현 protocol을 사용했다. 논문 수치와 비교할 때 이를 명시한다.
RTF는 GPU 동기화·warmup 후 측정하지만 장치가 다르면 논문 RTF와 직접 비교하지 않는다.
GT audio와 baseline 시스템 결과도 같은 `score` 명령으로 평가할 수 있다.

Baseline 모델 자체의 학습/생성 코드는 포함하지 않는다. 각 공식 baseline에서 **동일한
case ID와 prompt 조합**으로 생성한 뒤, 다음 스키마의 JSONL을 만들어 평가한다.
따라서 StableVC 실험을 실행하는 데 다른 baseline 코드가 필요하지는 않으며,
Table 1/2의 baseline 행까지 채우려면 해당 시스템의 생성 음성이 별도로 필요하다.

```json
{"id":"vc_00000","generated":"/outputs/baseline.wav","text":"Ground truth words","style":"/prompts/style.wav","timbre":["/prompts/target.wav"],"source":"/inputs/source.wav"}
```

Baseline RTF를 평가하려면 같은 측정 범위의 `elapsed_seconds`, `duration_seconds`도
기록한다. 없는 timing은 빈 값으로 두며 추정하지 않는다.

### G. nMOS 및 style/timbre similarity 청취 평가

`systems.json`에 모델별 `results.jsonl` 경로를 적는다.

```json
{"StableVC":"results/stablevc/table2_full/results.jsonl","Baseline":"results/baseline/results.jsonl"}
```

```bash
python scripts/experiments.py listening-pack --systems systems.json \
  --output-dir results/listening --listeners 20

# 청취 후 평점을 입력한 CSV를 집계
python scripts/experiments.py listening-score --ratings results/listening/ratings.csv \
  --key results/listening/PRIVATE_key.jsonl --output results/listening/mos.json
```

평가용 음성은 무작위 sample ID로 복사되며 `ratings.csv`에 nMOS/sMOS-p/sMOS-s를
1~5점으로 기록한다. `PRIVATE_key.jsonl`은 진행자만 보관하고 청취자에게 배포하지 않는다.
평점 결과에는 utterance별 평균을 bootstrap한 95% CI와 청취자/평점/발화 수를 기록한다.
이 단계의 평점은 사람이 입력해야 하며 UTMOS로 대체하지 않는다.

### 검증 범위와 참고 구현

```bash
python -m unittest tests.test_training tests.test_experiments
```

테스트는 prior 영향/gradient, 네 ablation, 서로 다른 frame rate의 duration 정렬,
HiFi-GAN mel reference 일치, WER/DTW 집계, 블라인드 청취 집계, checkpoint 재개,
실제 WAV 입력 + 테스트 adapter 경로, 작은 모델 5개 학습 + 12개 평가를 검증한다.
CUDA 및 실제 외부 대형 checkpoint로 논문 점수를 재현했다는 검증은 별도다.

Adapter/API 확인에 사용한 upstream:
[FACodec](https://github.com/open-mmlab/Amphion/tree/main/models/codec/ns3_codec),
[UniSpeech verification](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification),
[HiFi-GAN mel](https://github.com/jik876/hifi-gan/blob/master/meldataset.py),
[HuBERT CTC](https://huggingface.co/facebook/hubert-large-ls960-ft),
[SpeechMOS](https://github.com/tarepan/SpeechMOS).

### Server compatibility fixes (2026-12-04)

- pyworld requires pkg_resources: use setuptools >=65.5.1,<81 (server tested with 80.9.0).
- WavLM and HuBERT CTC now restore legacy weight-norm keys with native strict state loading.
- Regenerate centroids made while positional weights were newly initialized: fit_kmeans.py --overwrite.
- The supplied UniSpeech WavLM checkpoint has a 256-dimensional speaker embedding; train.json now matches it.
- Public default HF models use token=False so an expired cached login cannot block downloads.
