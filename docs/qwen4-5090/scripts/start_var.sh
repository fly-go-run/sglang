#!/usr/bin/env bash
set -e
. /root/venv/bin/activate
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/root/.cargo/bin:$PATH
# qprec scoring: 128-row logprob chunks fit the ~0.5 GB left at --mem-fraction-static 0.90
export SGLANG_LOGPROB_CHUNK_SIZE=128
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
exec sglang serve \
  --model-path /root/models/Qwen4-35B-A3B-NVFP4 \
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
  --speculative-draft-model-path /root/models/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 --speculative-draft-attention-backend fa4 \
  --speculative-use-block-verification \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  "$@" --admin-api-key localprof --host 127.0.0.1 --port 30000
