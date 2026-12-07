#!/usr/bin/env bash
# Fetches/organizes the 4 frozen pretrained models StableVC needs, into the
# fixed local layout `stablevc/pretrained.py` loads from:
#
#   pretrained/
#     wavlm-large/        <- auto (Hugging Face Hub)
#     facodec/             <- auto, BEST-EFFORT (verify against Amphion's own repo)
#     wavlm_tdcnn_sv/       <- MANUAL (no HF mirror)
#     hifigan/              <- MANUAL (no HF mirror)
#
# Usage:
#   bash scripts/download_pretrained.sh [PRETRAINED_DIR]   # default: ./pretrained
set -euo pipefail

PRETRAINED_DIR="${1:-pretrained}"
mkdir -p "$PRETRAINED_DIR"/{wavlm-large,facodec,wavlm_tdcnn_sv,hifigan}

echo "==> [1/4] WavLM-large (content extractor) -- Hugging Face Hub"
python - "$PRETRAINED_DIR/wavlm-large" <<'PY'
import sys
from huggingface_hub import snapshot_download
dest = sys.argv[1]
path = snapshot_download(repo_id="microsoft/wavlm-large", local_dir=dest, token=False)
print("  saved to", path)
PY

echo "==> [2/4] FACodec style extractor -- Hugging Face Hub (best-effort repo id)"
echo "    NOTE: verify this repo id against https://github.com/open-mmlab/Amphion"
echo "    (models/codec/ns3_codec) before trusting it for the report."
set +e
python - "$PRETRAINED_DIR/facodec" <<'PY'
import sys
from huggingface_hub import snapshot_download
dest = sys.argv[1]
path = snapshot_download(repo_id="amphion/naturalspeech3_facodec", local_dir=dest, token=False)
print("  saved to", path)
PY
facodec_status=$?
set -e
if [ "$facodec_status" -ne 0 ]; then
    echo "  !! auto-download failed. Get the FACodec checkpoint manually per:"
    echo "     https://github.com/open-mmlab/Amphion/tree/main/models/codec/ns3_codec"
    echo "     and place it under $PRETRAINED_DIR/facodec/"
fi

cat <<EOF

==> [3/4] WavLM-TDCNN speaker-verification model (timbre prior v_p) -- MANUAL
    No official Hugging Face mirror. Download the WavLM-TDNN checkpoint from:
      https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification
    (follow that repo's README for the exact checkpoint link) and place the
    .pt/.pth file under:
      $PRETRAINED_DIR/wavlm_tdcnn_sv/

==> [4/4] HiFi-GAN vocoder -- MANUAL
    No official Hugging Face mirror. Download a generator checkpoint + its
    matching config.json from:
      https://github.com/jik876/hifi-gan
    (follow that repo's README -- "Pretrained Model" section) and place both
    files under:
      $PRETRAINED_DIR/hifigan/

Also clone the three upstream repos somewhere and export their paths so
stablevc/pretrained.py can import their model-definition code:
  export AMPHION_REPO_DIR=/path/to/Amphion
  export UNISPEECH_REPO_DIR=/path/to/UniSpeech/downstreams/speaker_verification
  export HIFIGAN_REPO_DIR=/path/to/hifi-gan

When all 4 are in place:
  python -c "
from stablevc import StableVC, StableVCConfig
from stablevc.pretrained import load_all
model = load_all(StableVC(StableVCConfig()))
"
EOF
