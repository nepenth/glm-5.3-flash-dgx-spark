#!/usr/bin/env bash
# Reproducible 2-node TP2 export helper for GLM-5.3-Flash NVFP4 + MXFP8-only DFlash2 w=8 + TP2 Async Grammar (m12)
# Usage:
#   Worker (Rank 1): RANK=1 RENDEZVOUS=192.168.100.10:29500 ./scripts/export-core.sh
#   Head   (Rank 0): RANK=0 RENDEZVOUS=192.168.100.10:29500 MODEL_DIR=/mnt/models/DevelopingDad--GLM-5.3-Flash-FP4-Local-Abliterated ./scripts/export-core.sh
set -euo pipefail

RANK="${RANK:?Set RANK=0 (head) or RANK=1 (worker)}"
RENDEZVOUS="${RENDEZVOUS:-192.168.100.10:29500}"
FLARE_ROOT="${FLARE_ROOT:-$HOME/src/hyperflare-m12}"
VENV_BIN="${FLARE_ROOT}/.venv/bin"

# Keep NVFP4 target weights 100% unmodified; quantize ONLY the 5-layer DFlash2 drafter to MXFP8.
export FLARE_DFLASH2_ONLINE_MXFP8=1
export FLARE_GLM53_FUSED_KDA_SM121=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PATH="${VENV_BIN}:${HOME}/.local/bin:${PATH}"

if [[ "$RANK" == "1" ]]; then
  exec "${VENV_BIN}/ignition" join "${RENDEZVOUS}" \
    --rank 1 \
    --ranks 2 \
    --gpu 0
elif [[ "$RANK" == "0" ]]; then
  MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to local or read-only NFS checkpoint path}"
  REPO_ID="${REPO_ID:-DevelopingDad/GLM-5.3-Flash-FP4-Local-Abliterated}"
  exec "${VENV_BIN}/ignition" export "${MODEL_DIR}" \
    --repo-id "${REPO_ID}" \
    --ranks 2 \
    --gpus 0 \
    --rendezvous "${RENDEZVOUS}" \
    --max-concurrency 4 \
    --prefill-chunk-size 8192 \
    --speculative-method dflash2 \
    --mtp-draft-tokens 7 \
    --speculative-token-capacity 128 \
    --image-concurrency 4 \
    --draft-head-quantization nvfp4 \
    --row-shard-prefill \
    --row-shard-attention \
    --autotune-effort default \
    --verbose
else
  echo "Invalid RANK=${RANK} (expected 0 or 1)" >&2
  exit 1
fi
