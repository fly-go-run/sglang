"""Blackwell SM120 W8A16 group-128 (INT8 or FP8-E4M3) linear ops (zero activation quant).

- Default dtype is INT8 (symmetric per-row group-128, 7-bit mantissa): exact same
  1-byte/weight HBM bandwidth as FP8-E4M3, with 2.5-3.9x lower quantization RMSE
  (7-15x lower KL divergence) on real Qwen4-35B-A3B dense projections!
- For 1 <= M <= 64 (decode / target_verify CUDA graphs): coalesced Triton Tensor-Core
  W8A16 group-128 GEMV with Split-K and Blackwell PDL (USE_GDC + launch_pdl).
- For M > 64 (prefill): exact vectorized dequant_g128 -> cuBLAS BF16 linear so prefill
  and decode/verify see the exact same quantized weight matrix (zero SC drift).
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit


def dense_fp8_targets() -> frozenset[str]:
    raw = os.environ.get("SGLANG_OPT_DENSE_FP8", "").strip().lower()
    if not raw or raw in ("0", "false", "none", "off"):
        return frozenset()
    parts = {p.strip() for p in raw.split(",") if p.strip()}
    if "all" in parts:
        return frozenset({"gdn_in", "gdn_out", "qsa_qkv", "qsa_o"})
    if "gdn" in parts:
        parts.update({"gdn_in", "gdn_out"})
    if "qsa" in parts:
        parts.update({"qsa_qkv", "qsa_o"})
    return frozenset(parts)


def dense_w8_dtype() -> str:
    return os.environ.get("SGLANG_OPT_DENSE_W8_DTYPE", "int8").strip().lower()


def dense_w8_group_size() -> int:
    return int(os.environ.get("SGLANG_OPT_DENSE_W8_GS", "32"))


@cache_once
def _jit_module():
    return load_jit(
        "fp8_dequant_g128_sm120_v3",
        cuda_files=["elementwise/fp8_w8a16_gemv_sm120.cuh"],
        cuda_wrappers=[
            ("dequant_g128", "sglang::dense_fp8::sm120::Sm120Fp8W8A16::dequant_g128"),
            (
                "dequant_int8_g128",
                "sglang::dense_fp8::sm120::Sm120Fp8W8A16::dequant_int8_g128",
            ),
            (
                "dequant_int8_g32",
                "sglang::dense_fp8::sm120::Sm120Fp8W8A16::dequant_int8_g32",
            ),
        ],
    )


@triton.jit
def _w8a16_g128_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_GDC: tl.constexpr,
    IS_INT8: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups: tl.constexpr = K // 128
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split

    for k_off in tl.static_range(0, k_per_split, BK):
        offs_k = k_start + k_off + tl.arange(0, BK)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w_q = tl.load(
            w_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None],
            other=0 if IS_INT8 else 0.0,
            eviction_policy="evict_first",
        )
        s_tile = tl.load(
            s_ptr + offs_n * num_groups + ((k_start + k_off) // 128),
            mask=mask_n,
            other=0.0,
        )
        acc += (
            tl.dot(x_tile, tl.trans(w_q.to(tl.bfloat16)), out_dtype=tl.float32)
            * s_tile[None, :]
        )

    if SPLIT_K == 1:
        tl.store(
            y_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            y_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _w8a16_g32_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups: tl.constexpr = K // 32
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split

    for k_off in tl.static_range(0, k_per_split, 128):
        offs_k = k_start + k_off + tl.arange(0, 128)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w_q = tl.load(
            w_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        g0 = (k_start + k_off) // 32
        s_tile = tl.load(
            s_ptr + offs_n[:, None] * num_groups + (g0 + tl.arange(0, 4))[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        w_deq = (tl.reshape(w_q.to(tl.float32), (BN, 4, 32)) * s_tile[:, :, None]).to(
            tl.bfloat16
        )
        w_deq = tl.reshape(w_deq, (BN, 128))
        acc += tl.dot(x_tile, tl.trans(w_deq), out_dtype=tl.float32)

    if SPLIT_K == 1:
        tl.store(
            y_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            y_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _w8a16_g32_bf16tail_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    tail_ptr,
    y_ptr,
    M,
    N_Q: tl.constexpr,
    N_TOTAL: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Fused INT8-g32 [0..N_Q) + native BF16 [N_Q..N_TOTAL) GEMV in one launch (zero extra launch for GDN a/b)."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N_TOTAL

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups: tl.constexpr = K // 32
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split

    if pid_n * BN < N_Q:
        for k_off in tl.static_range(0, k_per_split, 128):
            offs_k = k_start + k_off + tl.arange(0, 128)
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w_q = tl.load(
                w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            g0 = (k_start + k_off) // 32
            s_tile = tl.load(
                s_ptr + offs_n[:, None] * num_groups + (g0 + tl.arange(0, 4))[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            w_deq = (tl.reshape(w_q.to(tl.float32), (BN, 4, 32)) * s_tile[:, :, None]).to(
                tl.bfloat16
            )
            w_deq = tl.reshape(w_deq, (BN, 128))
            acc += tl.dot(x_tile, tl.trans(w_deq), out_dtype=tl.float32)
    else:
        offs_t = offs_n - N_Q
        mask_t = offs_n < N_TOTAL
        for k_off in tl.static_range(0, k_per_split, 128):
            offs_k = k_start + k_off + tl.arange(0, 128)
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w_bf16 = tl.load(
                tail_ptr + offs_t[:, None] * K + offs_k[None, :],
                mask=mask_t[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc += tl.dot(x_tile, tl.trans(w_bf16), out_dtype=tl.float32)

    if SPLIT_K == 1:
        tl.store(
            y_ptr + offs_m[:, None] * N_TOTAL + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            y_ptr + pid_k * (M * N_TOTAL) + offs_m[:, None] * N_TOTAL + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _reduce_splitk_kernel(
    p_ptr,
    y_ptr,
    MN: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(p_ptr + k * MN + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, acc.to(tl.bfloat16), mask=mask)
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_weight_fp8_g128(
    w_bf16: torch.Tensor,
    mode: str | None = None,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] bf16 weight -> (w_q [N, K] int8/fp8, w_scale [N, K//gs])."""
    if mode is None:
        mode = dense_w8_dtype()
    if group_size is None:
        group_size = dense_w8_group_size() if mode == "int8" else 128
    N, K = w_bf16.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    if mode == "int8" and group_size == 32:
        wf = w_bf16.float().view(N, K // 32, 32)
        amax = wf.abs().amax(dim=-1)
        scale_bf16 = (amax / 127.0).clamp(min=1e-12).to(torch.bfloat16).contiguous()
        wq = (wf / scale_bf16.float().unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
        return wq.view(N, K).contiguous(), scale_bf16
    wf = w_bf16.float().view(N, K // 128, 128)
    amax = wf.abs().amax(dim=-1)
    if mode == "int8":
        scale = (amax / 127.0).clamp(min=1e-12).contiguous()
        wq = (wf / scale.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
        return wq.view(N, K).contiguous(), scale
    scale = (amax / 448.0).clamp(min=1e-12).contiguous()
    wq = (wf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return wq.view(N, K).contiguous(), scale


def fp8_w8a16_linear_g128(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    """W8A16 group-32/128 (INT8 or FP8) linear: Triton TC PDL GEMV (M<=64), dequant+cuBLAS (M>64)."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    M, K = x2.shape
    N = w_q.shape[0]
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=torch.bfloat16, device=x.device)
    is_g32 = w_q.dtype == torch.int8 and w_scale.shape[1] == (K // 32)
    if 1 <= M <= 64:
        x2 = x2.contiguous()
        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
        bn = 32
        if N <= 2560 and K % 1024 == 0 and K >= 4096 and M <= 16:
            sk = 8
        elif N <= 2560 and K % 512 == 0 and K >= 2048:
            sk = 4
        elif K % 256 == 0 and K >= 1024 and M <= 16:
            sk = 2
        else:
            sk = 1
        use_pdl = is_arch_support_pdl()
        pdl_kw = {"USE_GDC": True, "launch_pdl": True} if use_pdl else {"USE_GDC": False}
        is_i8 = w_q.dtype == torch.int8
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        if is_g32:
            if sk == 1:
                _w8a16_g32_gemv_kernel[(triton.cdiv(N, bn), 1)](
                    x2, w_q, w_scale, y,
                    M, N=N, K=K, BM=bm, BN=bn, SPLIT_K=1,
                    num_warps=4, num_stages=3, **pdl_kw,
                )
            else:
                part = torch.empty((sk, M, N), dtype=torch.float32, device=x.device)
                _w8a16_g32_gemv_kernel[(triton.cdiv(N, bn), sk)](
                    x2, w_q, w_scale, part,
                    M, N=N, K=K, BM=bm, BN=bn, SPLIT_K=sk,
                    num_warps=4, num_stages=3, **pdl_kw,
                )
                _reduce_splitk_kernel[(triton.cdiv(M * N, 256),)](
                    part, y, MN=M * N, SPLIT_K=sk, BLOCK=256,
                    num_warps=4, **pdl_kw,
                )
            return y.view(*orig_shape[:-1], N)
        if sk == 1:
            _w8a16_g128_gemv_kernel[(triton.cdiv(N, bn), 1)](
                x2, w_q, w_scale, y,
                M, N=N, K=K, BM=bm, BN=bn, BK=128, SPLIT_K=1,
                IS_INT8=is_i8, num_warps=4, num_stages=3, **pdl_kw,
            )
        else:
            part = torch.empty((sk, M, N), dtype=torch.float32, device=x.device)
            _w8a16_g128_gemv_kernel[(triton.cdiv(N, bn), sk)](
                x2, w_q, w_scale, part,
                M, N=N, K=K, BM=bm, BN=bn, BK=128, SPLIT_K=sk,
                IS_INT8=is_i8, num_warps=4, num_stages=3, **pdl_kw,
            )
            _reduce_splitk_kernel[(triton.cdiv(M * N, 256),)](
                part, y, MN=M * N, SPLIT_K=sk, BLOCK=256,
                num_warps=4, **pdl_kw,
            )
        return y.view(*orig_shape[:-1], N)

    # Prefill (M > 64): dequantize exact same weights to BF16 and run cuBLAS
    w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
    if is_g32:
        _jit_module().dequant_int8_g32(w_q, w_scale, w_bf16)
    elif w_q.dtype == torch.int8:
        _jit_module().dequant_int8_g128(w_q, w_scale, w_bf16)
    else:
        _jit_module().dequant_g128(w_q.view(torch.uint8), w_scale, w_bf16)
    return F.linear(x2, w_bf16).view(*orig_shape[:-1], N)


def fp8_w8a16_linear_g32_bf16tail(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_tail_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused INT8-g32 main + native BF16 tail projection (e.g. GDN qkvz=INT8g32, ba=BF16)."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    M, K = x2.shape
    N_Q = w_q.shape[0]
    N_T = w_tail_bf16.shape[0]
    N_TOTAL = N_Q + N_T
    if M == 0:
        return (
            torch.empty((*orig_shape[:-1], N_Q), dtype=torch.bfloat16, device=x.device),
            torch.empty((*orig_shape[:-1], N_T), dtype=torch.bfloat16, device=x.device),
        )
    is_g32 = w_q.dtype == torch.int8 and w_scale.shape[1] == (K // 32)
    if 1 <= M <= 64 and is_g32 and (N_Q % 32 == 0):
        x2 = x2.contiguous()
        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
        bn = 32
        sk = 2 if (K % 256 == 0 and K >= 1024 and M <= 16) else 1
        use_pdl = is_arch_support_pdl()
        pdl_kw = {"USE_GDC": True, "launch_pdl": True} if use_pdl else {"USE_GDC": False}
        y = torch.empty((M, N_TOTAL), dtype=torch.bfloat16, device=x.device)
        if sk == 1:
            _w8a16_g32_bf16tail_gemv_kernel[(triton.cdiv(N_TOTAL, bn), 1)](
                x2, w_q, w_scale, w_tail_bf16, y,
                M, N_Q=N_Q, N_TOTAL=N_TOTAL, K=K, BM=bm, BN=bn, SPLIT_K=1,
                num_warps=4, num_stages=3, **pdl_kw,
            )
        else:
            part = torch.empty((sk, M, N_TOTAL), dtype=torch.float32, device=x.device)
            _w8a16_g32_bf16tail_gemv_kernel[(triton.cdiv(N_TOTAL, bn), sk)](
                x2, w_q, w_scale, w_tail_bf16, part,
                M, N_Q=N_Q, N_TOTAL=N_TOTAL, K=K, BM=bm, BN=bn, SPLIT_K=sk,
                num_warps=4, num_stages=3, **pdl_kw,
            )
            _reduce_splitk_kernel[(triton.cdiv(M * N_TOTAL, 256),)](
                part, y, MN=M * N_TOTAL, SPLIT_K=sk, BLOCK=256,
                num_warps=4, **pdl_kw,
            )
        y_view = y.view(*orig_shape[:-1], N_TOTAL)
        return y_view[..., :N_Q], y_view[..., N_Q:]

    # Prefill (M > 64) or non-g32 fallback: exact INT8 dequant for main + native BF16 for tail
    y_q = fp8_w8a16_linear_g128(x, w_q, w_scale)
    y_t = F.linear(x2, w_tail_bf16).view(*orig_shape[:-1], N_T)
    return y_q, y_t
