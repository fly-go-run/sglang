#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export SGLANG_DFLASH_DRAFT_LM_HEAD_DTYPE=nvfp4
export SGLANG_OPT_MHC_FUSION=1
export SGLANG_DFLASH_DRAFT_BODY_DTYPE=nvfp4
export SGLANG_OPT_MOE_FUSION=1
export SGLANG_OPT_GDN_FUSION=1
export SGLANG_OPT_DENSE_FP8=gdn_in,qsa,gdn_out_u8g16,shared_down_u8g16
export SGLANG_OPT_DENSE_W8_DTYPE=int8
export SGLANG_OPT_DENSE_W8_GS=32
export SGLANG_OPT_TARGET_LM_HEAD_W8=g16_asym

exec "${SCRIPT_DIR}/start_var.sh" \
  --enable-linear-replayssm-spec \
  --kv-cache-dtype fp4_e4m3_block16 \
  --speculative-draft-kv-cache-dtype auto \
  --max-total-tokens 98304 \
  --max-mamba-cache-size 80 \
  "$@"
