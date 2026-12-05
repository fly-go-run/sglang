#!/usr/bin/env bash
set -euo pipefail
VENV_DIR="${VENV_DIR:-/root/venv}"
MODEL_DIR="${MODEL_DIR:-/root/models}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"

if [ -f "${VENV_DIR}/bin/activate" ]; then
  # shellcheck disable=SC1091
  . "${VENV_DIR}/bin/activate"
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${HOME}/.cargo/bin:${PATH}"
# qprec scoring: 128-row logprob chunks fit the ~0.5 GB left at --mem-fraction-static 0.90
export SGLANG_LOGPROB_CHUNK_SIZE="${SGLANG_LOGPROB_CHUNK_SIZE:-128}"
export PYTHONUNBUFFERED=1

exec sglang serve \
  --model-path "${MODEL_DIR}/Qwen4-35B-A3B-NVFP4" \
  --trust-remote-code --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --ple-offload-embedding \
  --mem-fraction-static 0.90 \
  --max-total-tokens 32768 \
  --max-running-requests 16 \
  --chunked-prefill-size 2048 \
  --cuda-graph-backend-prefill disabled \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "${MODEL_DIR}/Qwen4-35B-A3B-Dflash2" \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 --speculative-draft-attention-backend fa4 \
  --speculative-use-block-verification \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  "$@" --host "${HOST}" --port "${PORT}"
