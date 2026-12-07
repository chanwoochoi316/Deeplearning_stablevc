# StableVC 실행 방법

서버 프로젝트: `/data1/shared/tmp/dl_ck/StableVC`  
데이터: `/data1/shared/datasets`  
모델: `/data1/shared/cache/huggingface/hub`  
아래 명령은 GPU 3 한 대와 `configs/experiments_gpu3.json`을 사용한다.

## 1. 접속할 때마다 실행

```bash
conda activate stablevc
cd /data1/shared/tmp/dl_ck/StableVC

export HF_HUB_CACHE=/data1/shared/cache/huggingface/hub
export TORCH_HOME="$HF_HUB_CACHE/torch"
export AMPHION_REPO_DIR="$PWD/external/Amphion"
export UNISPEECH_REPO_DIR="$PWD/external/UniSpeech/downstreams/speaker_verification"
export HIFIGAN_REPO_DIR="$PWD/external/hifi-gan"

mkdir -p logs
```

이미 환경·모델·데이터 목록이 준비되어 있다면 2번부터 실행한다.

## 2. 학습 설정

수정할 파일: `configs/train_gpu3.json`의 `training` 항목.

| 설정 | 의미 |
|---|---|
| `batch_size` | GPU에 한 번에 넣는 음성 수 |
| `gradient_accumulation_steps` | optimizer 갱신 전 누적 횟수 |
| `max_steps` | 모델별 optimizer 갱신 목표 총횟수 |
| `validate_every` / `save_every` | 검증 / 저장 주기 |
| `keep_step_checkpoints` | `true`이면 스텝별 체크포인트 추가 저장 |

유효 배치 = `batch_size × gradient_accumulation_steps`. 재개할 때 batch·누적·precision을 바꾸면 오류가 난다. 설정 변경은 실행 중인 프로세스에 반영되지 않는다.

## 3. 학습

### Full만 학습 / 재개

```bash
nohup env CUDA_VISIBLE_DEVICES=3 python -u scripts/experiments.py train \
  --config configs/experiments_gpu3.json --variants full --resume \
  > logs/train_full_gpu3.log 2>&1 &

echo "PID: $!"
tail -f logs/train_full_gpu3.log
```

### Full + 네 가지 ablation 학습 / 재개

```bash
nohup env CUDA_VISIBLE_DEVICES=3 python -u scripts/experiments.py train \
  --config configs/experiments_gpu3.json --resume \
  > logs/train_all_gpu3.log 2>&1 &

echo "PID: $!"
tail -f logs/train_all_gpu3.log
```

위 두 명령 중 하나만 실행한다. `--resume`은 `last.pt`가 있으면 재개하고 없으면 처음부터 학습한다. 전체 학습은 `full`, `no_prior_multi`, `no_gate`, `no_grl`, `no_duration` 순서다.

## 4. 평가

같은 GPU의 학습이 끝나거나 중지된 뒤 실행한다. 평가에는 각 모델의 `best.pt`를 사용한다.

### Full 모델만으로 가능한 전체 평가

```bash
nohup env CUDA_VISIBLE_DEVICES=3 python -u scripts/experiments.py run \
  --config configs/experiments_gpu3.json \
  --jobs table1_full table2_full \
         table3_steps_1 table3_steps_2 table3_steps_5 \
         table3_steps_10 table3_steps_20 table4_full \
  > logs/eval_full_gpu3.log 2>&1 &

echo "PID: $!"
tail -f logs/eval_full_gpu3.log
```

### Full + 네 가지 ablation 전체 평가

5개 모델의 `best.pt`가 모두 있어야 한다.

```bash
nohup env CUDA_VISIBLE_DEVICES=3 python -u scripts/experiments.py run \
  --config configs/experiments_gpu3.json \
  > logs/eval_all_gpu3.log 2>&1 &

echo "PID: $!"
tail -f logs/eval_all_gpu3.log
```

### 일부 평가만 실행 / 다시 실행

```bash
# 한 작업만 실행
CUDA_VISIBLE_DEVICES=3 python scripts/experiments.py run \
  --config configs/experiments_gpu3.json --jobs table1_full

# 기존 결과를 덮어쓰고 다시 실행
CUDA_VISIBLE_DEVICES=3 python scripts/experiments.py run \
  --config configs/experiments_gpu3.json --jobs table1_full --overwrite

# 저장된 평가 요약으로 통합 표 다시 만들기
python scripts/experiments.py collect --config configs/experiments_gpu3.json
```

출력 폴더에 기존 파일이 있으면 `--overwrite` 없이 재실행할 수 없다.

## 5. 출력 위치

| 종류 | 프로젝트 기준 경로 |
|---|---|
| 학습 결과 | `checkpoints/experiments_gpu3/<variant>/` |
| 평가에 쓰는 모델 | `checkpoints/experiments_gpu3/<variant>/best.pt` |
| 학습 재개 모델 | `checkpoints/experiments_gpu3/<variant>/last.pt` |
| 학습 손실 로그 | `checkpoints/experiments_gpu3/<variant>/metrics.jsonl` |
| 전체 결과 표 | `results/stablevc_gpu3/tables.csv` |
| 작업별 결과·생성 WAV | `results/stablevc_gpu3/<job>/` |
| 음성별 점수 / 작업 요약 | 각 작업 폴더의 `scores.jsonl` / `summary.json` |
| 실행 로그 | `logs/` |

작업명: `table1_full`, `table2_full`, `table3_steps_1/2/5/10/20`, `table4_full`, `table4_no_prior_multi`, `table4_no_gate`, `table4_no_grl`, `table4_no_duration`.

---

## 처음 설치할 때만

### A. Python 환경과 외부 코드

```bash
cd /data1/shared/tmp/dl_ck/StableVC
conda create -n stablevc python=3.10 -y
conda activate stablevc

python -m pip install torch==2.5.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt -r requirements-eval.txt
python -m pip install transformers==4.44.2 s3prl==0.4.18

mkdir -p external
test -d external/Amphion || git clone https://github.com/open-mmlab/Amphion.git external/Amphion
test -d external/UniSpeech || git clone https://github.com/microsoft/UniSpeech.git external/UniSpeech
test -d external/hifi-gan || git clone https://github.com/jik876/hifi-gan.git external/hifi-gan
```

이어서 「1. 접속할 때마다 실행」의 환경변수를 설정한다.

### B. 모델 다운로드와 경로 설정

```bash
bash scripts/download_pretrained.sh "$HF_HUB_CACHE"
python scripts/configure_ldi.py --model-root "$HF_HUB_CACHE"
```

수동으로 준비할 파일:

| 다운로드 | 저장 위치 |
|---|---|
| [UniSpeech WavLM-large speaker verification 체크포인트](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification) | `$HF_HUB_CACHE/wavlm_tdcnn_sv/wavlm_large_finetune.pth` |
| [HiFi-GAN UNIVERSAL_V1 generator와 config](https://github.com/jik876/hifi-gan#pretrained-model) | `$HF_HUB_CACHE/hifigan/g_02500000`, `$HF_HUB_CACHE/hifigan/config.json` |

`configs/train_gpu3.json`의 `pretrained.directory`는 모델 루트, `pretrained.centroids`는 그 아래 `kmeans/centroids.pt`로 지정한다. `configs/experiments_gpu3.json`의 `metric_settings.pretrained_directory`도 같은 모델 루트로 지정한다. `configure_ldi.py`는 기본 `train.json`, `experiments.json`, `metric_settings.json`을 설정하며 GPU 3용 파일은 수정하지 않는다.

### C. 학습 목록과 K-means 생성

기존 학습에 사용한 manifest·centroid가 있으면 생략한다. 학습 재개 중에는 다시 만들지 않는다.

```bash
python scripts/prepare_manifest.py \
  --audio-root /data1/shared/datasets/librilight/small \
  --output-dir data/manifests \
  --speaker-depth 0 --min-seconds 6 --n-references 2

CUDA_VISIBLE_DEVICES=3 python scripts/fit_kmeans.py \
  --config configs/train_gpu3.json --device cuda
```

### D. 평가 목록 생성

기존 `data/eval/main_vc.jsonl`, `main_style.jsonl`이 있으면 생략한다.

```bash
python scripts/build_eval_catalog.py \
  --audio-root /data1/shared/datasets/vctk/wav48_silence_trimmed \
  --transcripts-root /data1/shared/datasets/vctk/txt \
  --mic-suffix _mic1 --speaker-prefix vctk: \
  --speakers p304 --max-per-group 20 --require-text \
  --output data/eval/sources.jsonl

python scripts/build_eval_catalog.py \
  --audio-root /data1/shared/datasets/vctk/wav48_silence_trimmed \
  --mic-suffix _mic1 --speaker-prefix vctk: \
  --speakers p225 p226 p227 p228 p229 p230 p231 p232 p233 p234 \
             p236 p237 p238 p239 p241 p243 p245 p246 p247 p251 \
  --output data/eval/timbres.jsonl

python scripts/build_eval_catalog.py \
  --audio-root '/data1/shared/datasets/esd/Emotion Speech Dataset' \
  --speaker-prefix esd: --speakers 0011 --style-depth 1 --max-per-group 2 \
  --output data/eval/styles.jsonl

python scripts/experiments.py prepare \
  --sources data/eval/sources.jsonl --timbres data/eval/timbres.jsonl \
  --styles data/eval/styles.jsonl --training-manifest data/manifests/train.jsonl \
  --samples 200 --n-references 2 --seed 42 --output-dir data/eval
```

### E. 학습 전 점검 (GPU 필요)

```bash
CUDA_VISIBLE_DEVICES=3 python scripts/experiments.py preflight \
  --config configs/train_gpu3.json --device cuda \
  --metric-settings configs/metric_settings.json
```

출력: `results/preflight/report.json`, `source.wav`, `vocoder_reconstruction.wav`.
