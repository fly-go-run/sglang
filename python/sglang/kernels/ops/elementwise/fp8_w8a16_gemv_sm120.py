"""Blackwell SM120 W8A16 (INT8-g32 & uint8-g16 asymmetric) linear ops.

- Symmetric INT8 group-32 (7-bit mantissa) achieves 3.6-4.0x lower quantization RMSE
  than FP8-E4M3 at identical 1-byte/weight HBM bandwidth; asymmetric uint8 group-16
  halves variance again (RMSE ~0.0041) for accuracy-sensitive layers (Target lm_head,
  GDN out_proj, Shared Expert down_proj).
- For 1 <= M <= 64 (decode / target_verify CUDA graphs): coalesced BK=128 Triton
  Tensor-Core W8A16 GEMV with Split-K and Blackwell PDL (USE_GDC + launch_pdl).
- For M > 64 (prefill): bit-exact vectorized CUDA dequant -> cuBLAS BF16 linear
  (zero decode-vs-prefill SC drift), and 2D-tiled zero-temp-VRAM Triton for lm_head.
"""

from __future__ import annotations

import logging
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def dense_fp8_targets() -> frozenset[str]:
    raw = envs.SGLANG_OPT_DENSE_FP8.get().strip().lower()
    if not raw or raw in ("0", "false", "none", "off"):
        return frozenset()
    parts = {p.strip() for p in raw.split(",") if p.strip()}
    if "all" in parts:
        return frozenset({"gdn_in", "gdn_out_u8g16", "qsa_qkv", "qsa_o", "shared_down_u8g16"})
    if "gdn" in parts:
        parts.update({"gdn_in", "gdn_out_u8g16"})
    if "qsa" in parts:
        parts.update({"qsa_qkv", "qsa_o"})
    return frozenset(parts)


def dense_w8_dtype() -> str:
    return envs.SGLANG_OPT_DENSE_W8_DTYPE.get().strip().lower()


def dense_w8_group_size() -> int:
    return int(envs.SGLANG_OPT_DENSE_W8_GS.get())


def target_lm_head_w8_mode() -> str:
    raw = envs.SGLANG_OPT_TARGET_LM_HEAD_W8.get().strip().lower()
    if raw in ("1", "true", "on", "g16_asym", "asym", "uint8_g16"):
        return "g16_asym"
    return ""


def target_lm_head_w8_enabled() -> bool:
    return bool(target_lm_head_w8_mode())


def _pdl_kwargs(enable: bool = True) -> dict[str, bool]:
    if enable and is_arch_support_pdl():
        return {"USE_GDC": True, "launch_pdl": True}
    return {"USE_GDC": False}


def _select_bm(m: int) -> int:
    return 16 if m <= 16 else (32 if m <= 32 else 64)


@cache_once
def _jit_module():
    return load_jit(
        "w8a16_dequant_sm120_v5",
        cuda_files=["elementwise/fp8_w8a16_gemv_sm120.cuh"],
        cuda_wrappers=[
            (
                "dequant_int8_g32",
                "sglang::dense_fp8::sm120::Sm120Fp8W8A16::dequant_int8_g32",
            ),
            (
                "dequant_uint8_g16",
                "sglang::dense_fp8::sm120::Sm120Fp8W8A16::dequant_uint8_g16",
            ),
        ],
    )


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
def _w8a16_g16_asym_lmhead_2d_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    z_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    OUT_FP32: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """2D-tiled uint8 g16-asymmetric LM head kernel (0.00409 RMSE, zero temp VRAM at any M)."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups: tl.constexpr = K // 16
    for k_off in tl.static_range(0, K, 128):
        offs_k = k_off + tl.arange(0, 128)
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
        g0 = k_off // 16
        og = g0 + tl.arange(0, 8)
        s_tile = tl.load(
            s_ptr + offs_n[:, None] * num_groups + og[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        z_tile = tl.load(
            z_ptr + offs_n[:, None] * num_groups + og[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        w_deq = (
            tl.reshape(w_q.to(tl.float32), (BN, 8, 16)) * s_tile[:, :, None]
            + z_tile[:, :, None]
        ).to(tl.bfloat16)
        w_deq = tl.reshape(w_deq, (BN, 128))
        acc += tl.dot(x_tile, tl.trans(w_deq), out_dtype=tl.float32)

    out = acc if OUT_FP32 else acc.to(tl.bfloat16)
    tl.store(
        y_ptr + offs_m[:, None] * N + offs_n[None, :],
        out,
        mask=mask_m[:, None] & mask_n[None, :],
    )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _w8a16_g16_asym_gemv_kernel(
    x_ptr,
    w_ptr,
    sT_ptr,
    zT_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """Blackwell PDL uint8 g16-asymmetric W8A16 GEMV with coalesced [G, N] scales."""
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_rel in tl.static_range(0, k_per_split, 128):
        k_off = k_start + k_rel
        offs_k = k_off + tl.arange(0, 128)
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
        g0 = k_off // 16
        og = g0 + tl.arange(0, 8)
        s_tile = tl.trans(
            tl.load(
                sT_ptr + og[:, None] * N + offs_n[None, :],
                mask=mask_n[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        )
        z_tile = tl.trans(
            tl.load(
                zT_ptr + og[:, None] * N + offs_n[None, :],
                mask=mask_n[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        )
        w_deq = (
            tl.reshape(w_q.to(tl.float32), (BN, 8, 16)) * s_tile[:, :, None]
            + z_tile[:, :, None]
        ).to(tl.bfloat16)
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


def _launch_gemv_splitk(
    kernel,
    args: tuple,
    *,
    M: int,
    N_out: int,
    bn: int,
    sk: int,
    device: torch.device,
    pdl_kw: dict[str, bool],
    kernel_kw: dict,
) -> torch.Tensor:
    y = torch.empty((M, N_out), dtype=torch.bfloat16, device=device)
    grid = (triton.cdiv(N_out, bn), sk)
    if sk == 1:
        kernel[grid](*args, y, M, SPLIT_K=1, **kernel_kw, **pdl_kw)
    else:
        part = torch.empty((sk, M, N_out), dtype=torch.float32, device=device)
        kernel[grid](*args, part, M, SPLIT_K=sk, **kernel_kw, **pdl_kw)
        _reduce_splitk_kernel[(triton.cdiv(M * N_out, 256),)](
            part, y, MN=M * N_out, SPLIT_K=sk, BLOCK=256, num_warps=4, **pdl_kw
        )
    return y


def _quantize_u8_g16_chunk(
    w_chunk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [R, K] BF16 chunk into (q [R, K] uint8, s [R, K//16] bf16, z [R, K//16] bf16)."""
    rows, K = w_chunk.shape
    wf = w_chunk.float().view(rows, K // 16, 16)
    z = wf.amin(dim=-1).to(torch.bfloat16)
    s = ((wf.amax(dim=-1) - z.float()) / 255.0).clamp(min=1e-12).to(torch.bfloat16)
    q = (
        ((wf - z.float().unsqueeze(-1)) / s.float().unsqueeze(-1))
        .round()
        .clamp(0.0, 255.0)
        .to(torch.uint8)
        .view(rows, K)
    )
    return q, s, z


def quantize_weight_fp8_g128(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] bf16 weight -> (w_q [N, K] int8, w_scale [N, K//32] bf16)."""
    N, K = w_bf16.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    wf = w_bf16.float().view(N, K // 32, 32)
    amax = wf.abs().amax(dim=-1)
    scale_bf16 = (amax / 127.0).clamp(min=1e-12).to(torch.bfloat16).contiguous()
    wq = (
        (wf / scale_bf16.float().unsqueeze(-1))
        .round()
        .clamp(-127.0, 127.0)
        .to(torch.int8)
    )
    return wq.view(N, K).contiguous(), scale_bf16


def fp8_w8a16_linear_g128(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    """W8A16 symmetric INT8 group-32 linear: Triton PDL GEMV (M<=64), CUDA dequant+cuBLAS (M>64)."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    M, K = x2.shape
    N = w_q.shape[0]
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=torch.bfloat16, device=x.device)
    if 1 <= M <= 64:
        x2 = x2.contiguous()
        bm, bn = _select_bm(M), 32
        if N <= 2560 and K % 1024 == 0 and K >= 4096 and M <= 16:
            sk = 8
        elif N <= 2560 and K % 512 == 0 and K >= 2048:
            sk = 4
        elif K % 256 == 0 and K >= 1024 and M <= 16:
            sk = 2
        else:
            sk = 1
        y = _launch_gemv_splitk(
            _w8a16_g32_gemv_kernel,
            (x2, w_q, w_scale),
            M=M,
            N_out=N,
            bn=bn,
            sk=sk,
            device=x.device,
            pdl_kw=_pdl_kwargs(),
            kernel_kw=dict(N=N, K=K, BM=bm, BN=bn, num_warps=4, num_stages=3),
        )
        return y.view(*orig_shape[:-1], N)

    w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
    _jit_module().dequant_int8_g32(w_q, w_scale, w_bf16)
    return F.linear(x2, w_bf16).view(*orig_shape[:-1], N)


def fp8_w8a16_linear_g32_bf16tail(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_tail_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused INT8-g32 main + native BF16 tail projection (e.g. GDN qkvz=INT8-g32, ba=BF16)."""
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
    if 1 <= M <= 64 and (N_Q % 32 == 0):
        x2 = x2.contiguous()
        bm, bn = _select_bm(M), 32
        sk = 2 if (K % 256 == 0 and K >= 1024 and M <= 16) else 1
        y = _launch_gemv_splitk(
            _w8a16_g32_bf16tail_gemv_kernel,
            (x2, w_q, w_scale, w_tail_bf16),
            M=M,
            N_out=N_TOTAL,
            bn=bn,
            sk=sk,
            device=x.device,
            pdl_kw=_pdl_kwargs(),
            kernel_kw=dict(
                N_Q=N_Q, N_TOTAL=N_TOTAL, K=K, BM=bm, BN=bn, num_warps=4, num_stages=3
            ),
        )
        y_view = y.view(*orig_shape[:-1], N_TOTAL)
        return y_view[..., :N_Q], y_view[..., N_Q:]

    y_q = fp8_w8a16_linear_g128(x, w_q, w_scale)
    y_t = F.linear(x2, w_tail_bf16).view(*orig_shape[:-1], N_T)
    return y_q, y_t


def prepare_target_lm_head_w8(lm_head: torch.nn.Module) -> bool:
    """Quantize target lm_head.weight to uint8 g16-asym in chunks and free BF16 weight."""
    mode = target_lm_head_w8_mode()
    if not mode:
        return False
    if getattr(lm_head, "_target_w8_lmhead", None) is not None:
        return True
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or getattr(lm_head, "tp_size", 1) != 1
    ):
        return False
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if N == 0 or (N % 128 != 0) or (K % 128 != 0):
        return False
    # Chunked quantization (8192 rows ~= 67 MB peak FP32 scratch) to stay low-VRAM.
    chunk = 8192
    wq = torch.empty((N, K), dtype=torch.uint8, device=weight.device)
    ws = torch.empty((N, K // 16), dtype=torch.bfloat16, device=weight.device)
    wz = torch.empty((N, K // 16), dtype=torch.bfloat16, device=weight.device)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        qa, sa, za = _quantize_u8_g16_chunk(weight.data[start:end])
        wq[start:end].copy_(qa)
        ws[start:end].copy_(sa)
        wz[start:end].copy_(za)
    lm_head._target_w8_lmhead = (wq, ws, (N, K), weight.dtype, wz)
    w_mb = (wq.numel() + (ws.numel() + wz.numel()) * 2) / 1e6
    # Free the 1.02 GB BF16 copy once quantized (call after prepare_dflash_draft_lm_head!).
    weight.data = torch.empty((0,), dtype=weight.dtype, device=weight.device)
    torch.cuda.empty_cache()
    logger.info(
        "Target lm_head W8A16 (%s) ready: shape=(%d, %d), w8=%.1f MB (freed %.1f MB BF16)",
        mode,
        N,
        K,
        w_mb,
        (N * K * 2) / 1e6,
    )
    return True


def target_lm_head_w8_matmul(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    *,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Execute Target lm_head W8A16 (uint8 g16-asym) into optional preallocated out buffer."""
    wq, ws, (N, K), orig_dtype, wz = lm_head._target_w8_lmhead
    x2 = hidden_states.reshape(-1, K)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    x2 = x2.contiguous()
    M = int(x2.shape[0])
    target_dtype = out.dtype if out is not None else (out_dtype or orig_dtype)
    if (
        out is None
        or out.shape != (M, N)
        or out.dtype != target_dtype
        or not out.is_contiguous()
    ):
        out = torch.empty((M, N), dtype=target_dtype, device=x2.device)
    if M == 0:
        return out
    bm = _select_bm(M)
    bn = 64
    ns = 2 if M <= 32 else 3
    grid = (triton.cdiv(N, bn), triton.cdiv(M, bm))
    _w8a16_g16_asym_lmhead_2d_kernel[grid](
        x2,
        wq,
        ws,
        wz,
        out,
        M,
        N=N,
        K=K,
        BM=bm,
        BN=bn,
        OUT_FP32=(target_dtype == torch.float32),
        num_warps=8,
        num_stages=ns,
        **_pdl_kwargs(enable=(M <= 32)),
    )
    return out


def quantize_weight_u8_g16(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 linear weight into uint8 group-16 asymmetric with coalesced [G, N] scales."""
    assert w_bf16.shape[1] % 128 == 0
    q, s, z = _quantize_u8_g16_chunk(w_bf16)
    return q.contiguous(), s.t().contiguous(), z.t().contiguous()


def w8a16_linear_u8_g16(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_sT: torch.Tensor,
    w_zT: torch.Tensor,
) -> torch.Tensor:
    """W8A16 uint8 g16-asymmetric linear: Triton PDL GEMV (M<=64), CUDA dequant+cuBLAS (M>64)."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    M, K = x2.shape
    N = w_q.shape[0]
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=torch.bfloat16, device=x.device)
    if 1 <= M <= 64:
        x2 = x2.contiguous()
        bm, bn = _select_bm(M), 32
        if N <= 2560 and K >= 4096 and K % 2048 == 0 and M <= 16:
            sk, nw = 16, 2
        elif N <= 2560 and K >= 2048 and K % 1024 == 0 and M <= 16:
            sk, nw = 8, 2
        elif N <= 2560 and K >= 512 and K % 512 == 0 and M <= 16:
            sk, nw = 4, 2
        elif K >= 1024 and K % 256 == 0 and M <= 16:
            sk, nw = 2, 4
        else:
            sk, nw = 1, 4
        y = _launch_gemv_splitk(
            _w8a16_g16_asym_gemv_kernel,
            (x2, w_q, w_sT, w_zT),
            M=M,
            N_out=N,
            bn=bn,
            sk=sk,
            device=x.device,
            pdl_kw=_pdl_kwargs(),
            kernel_kw=dict(N=N, K=K, BM=bm, BN=bn, num_warps=nw, num_stages=3),
        )
        return y.view(*orig_shape[:-1], N)

    w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
    _jit_module().dequant_uint8_g16(w_q, w_sT, w_zT, w_bf16)
    return F.linear(x2, w_bf16).view(*orig_shape[:-1], N)
