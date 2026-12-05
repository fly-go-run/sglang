# Qwen4-35B-A3B-NVFP4 + DFlash2 (RTX 5090 `sm_120`) Deploy Bundle

Self-contained deployment bundle exported from Vast.ai RTX 5090 (`0da6243`, 2026-12-05).
**No modified model weights are needed** — all quantizations (Draft NVFP4, Dense INT8-g32, Target `lm_head` / `GDN out_proj` / `Shared down_proj` `uint8 g16-asym`, FP4 KV) run online in memory during `load_weights()`.

## Contents

- `patches/` (`0001`–`0009`): Clean commit-by-commit `git format-patch` series from baseline `b97e242` (SGLang PR `#55182`) to `0da6243` (`P3.2c`).
- `sglang_opt_repo.bundle`: Full git bundle of all optimization branches (including archived experimental branches `opt/p23-adaptive-verify` and `opt/p32b-mhc-w8`).
- `overlay/python/sglang/...`: Exact final versions of all 18 modified/added Python, Triton, and JIT CUDA `.cuh` files (no `sgl-kernel` C++ wheel rebuild needed).
- `scripts/`: All production & historical launch scripts (`start_var.sh`, `start_p32c.sh`, `start_p33_fp4kv.sh`, `start_p33_fp4kv_clean.sh`, `ab_step.py`, `qprec.py`).
- `env/`: Verified software stack (`pip_freeze.txt`, `env_info.txt`: Python `3.12.3`, PyTorch `2.14.1+cu130`, CUDA `13.0`, FlashInfer `0.7.4`, `sgl_kernel 0.4.11`, RTX 5090 driver `595.99.02`).

## Deployment on a New Blackwell (`sm_120`) Cluster

1. **Install Base Environment & Original Weights**:
   - Install SGLang from PR `#55182` (editable install `pip install -e python`) with matching PyTorch `cu130` + `flashinfer` + `sgl-kernel` (see `env/pip_freeze.txt`).
   - Download original unmodified checkpoints from HuggingFace:
     - `RadixArk/Qwen4-35B-A3B-NVFP4` → e.g. `/root/models/Qwen4-35B-A3B-NVFP4`
     - `RadixArk/Qwen4-35B-A3B-Dflash2` → e.g. `/root/models/Qwen4-35B-A3B-Dflash2`

2. **Apply Code Overlay (18 files under `python/sglang/`)**:
   ```bash
   cp -r deploy_bundle/overlay/python/sglang/* /path/to/sglang/python/sglang/
   ```
   *(Or inspect / cherry-pick individual commits from `patches/` or `git clone sglang_opt_repo.bundle`.)*

3. **Launch Serving (Choose Profile)**:
   - Update model paths inside `scripts/start_var.sh` if different from `/root/models/...`.
   - **Strict Lossless Default (`6.06 ms/step`, `qprec` v2 PASS, 32K KV, `cc<=10`)**:
     ```bash
     ./scripts/start_p32c.sh
     ```
   - **Long-Context & High-Concurrency Blackwell FP4 KV (`6.08 ms/step`, 98K KV, 50K+ NIAH, `cc<=16`, `1,156 tok/s` peak)**:
     ```bash
     ./scripts/start_p33_fp4kv.sh
     ```
     *(Use `./scripts/start_p33_fp4kv_clean.sh` for `cc<=10` with `2.56 GB` extra VRAM headroom.)*

4. **First-Run Note**:
   - First startup will JIT-compile the 3 custom `.cuh` kernels (`fp8_w8a16_gemv_sm120.cuh`, `hc_combine_decode.cuh`, `fused_router_align_qwen4.cuh`) automatically and cache them on disk.
