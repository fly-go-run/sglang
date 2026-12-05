"""Fused HC low-rank mix for decode-size batches.

One persistent kernel replaces the five-kernel `GatedResidual._mix_compute` chain.
One CTA per SM keeps every CTA resident, so the software grid barrier cannot deadlock;
the last CTA to finish resets the barrier counters,
so a captured CUDA graph replays with them in their initial state.
Row counts beyond ``_FUSED_MIX_MAX_ROWS`` stay on the torch.compile path.
"""

from __future__ import annotations
import os

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.utils import is_npu

_is_npu = is_npu()

_FUSED_MIX_MAX_ROWS = 16


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    zero_span = ROWS * LOWRANK
    offs_z = tl.arange(0, 256)
    for z0 in range(pid * 256, zero_span, num_ctas * 256):
        idx = z0 + offs_z
        tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
    _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc,
            mask=mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(3, dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


def _deterministic_inference() -> bool:
    from sglang.srt.runtime_context import get_exec

    try:
        exec_cfg = get_exec()
    except ValueError:
        return False
    return bool(exec_cfg.deterministic.enable_deterministic_inference)


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    # The persistent kernel accumulates the down projection with
    # device-scope atomics, so summation order varies across replays.
    if _deterministic_inference():
        return False
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        out,
        _get_counters(device),
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out


@triton.jit
def _hc_mix_down_gate_kernel(
    x_ptr,
    w_down_ptr,
    inject_w_ptr,
    out_ptr,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    N_OUT: tl.constexpr,
    HC: tl.constexpr,
    num_rows,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    n_base = pid_n * BLOCK_N
    offs_n_local = tl.arange(0, BLOCK_N)
    offs_n = n_base + offs_n_local
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)

    if HAS_GATE and n_base >= LOWRANK:
        mask_c = offs_n_local < HC
        for k0 in range(0, k_per_split, BLOCK_K):
            offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w = tl.load(
                inject_w_ptr + offs_n_local[:, None] * K + offs_k[None, :],
                mask=mask_c[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = tl.dot(x, tl.trans(w), acc)
        tl.atomic_add(
            out_ptr + offs_m[:, None] * N_OUT + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_c[None, :],
            sem="relaxed",
            scope="gpu",
        )
    else:
        for k0 in range(0, k_per_split, BLOCK_K):
            offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w = tl.load(
                w_down_ptr + offs_n[:, None] * K + offs_k[None, :],
                eviction_policy="evict_first",
            )
            acc = tl.dot(x, tl.trans(w), acc)
        tl.atomic_add(
            out_ptr + offs_m[:, None] * N_OUT + offs_n[None, :],
            acc,
            mask=mask_m[:, None],
            sem="relaxed",
            scope="gpu",
        )


@triton.jit
def _hc_mix_up_clear_kernel(
    t_raw_ptr,
    clear_ptr,
    w_up_perm_ptr,
    x_ptr,
    out_ptr,
    gate_ptr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    N_OUT: tl.constexpr,
    num_rows,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_GATE: tl.constexpr,
    DO_CLEAR: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    offs_j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_g = tl.arange(0, HC)
    offs_jg = pid * (BLOCK_J * HC) + tl.arange(0, BLOCK_J * HC)

    if DO_CLEAR:
        z_start = pid * 128
        if z_start < ROWS * N_OUT:
            offs_z = z_start + tl.arange(0, 128)
            tl.store(clear_ptr + offs_z, 0.0, mask=offs_z < ROWS * N_OUT)

    if HAS_GATE and pid == 0:
        offs_c = tl.arange(0, HC)
        g = tl.load(
            t_raw_ptr + offs_m[:, None] * N_OUT + (LOWRANK + offs_c)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        tl.store(
            gate_ptr + offs_m[:, None] * HC + offs_c[None, :],
            2.0 * tl.sigmoid(g * inv_hc),
            mask=mask_m[:, None],
        )

    acc = tl.zeros((ROWS, BLOCK_J * HC), dtype=tl.float32)
    for r0 in tl.static_range(0, LOWRANK, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        a = tl.load(t_raw_ptr + offs_m[:, None] * N_OUT + offs_r[None, :]) * inv_hc
        t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
        w = tl.load(
            w_up_perm_ptr + offs_jg[:, None] * LOWRANK + offs_r[None, :],
            eviction_policy="evict_first",
        )
        acc = tl.dot(t, tl.trans(w), acc)

    gate = tl.sigmoid(tl.reshape(acc, (ROWS, BLOCK_J, HC)))
    xg = tl.load(
        x_ptr
        + offs_m[:, None, None] * (HC * HS)
        + offs_g[None, :, None] * HS
        + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * tl.trans(xg, (0, 2, 1)), axis=2) * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


_t_pair_cache = {}


def _get_t_buffers(device: torch.device):
    bufs = _t_pair_cache.get(device)
    if bufs is None:
        # 2 ping-pong buffers for even-count combine layers + 1 standalone for final mixer
        bufs = (
            torch.zeros((16, 272), dtype=torch.float32, device=device),
            torch.zeros((16, 272), dtype=torch.float32, device=device),
            torch.zeros((16, 272), dtype=torch.float32, device=device),
        )
        _t_pair_cache[device] = bufs
    return bufs


def fused_hc_mix_2k(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up_perm: torch.Tensor,
    hc: int,
    hs: int,
    inject_w: torch.Tensor | None = None,
    pingpong_slot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Two-kernel split-K HC mix (HC=4, HS=2048, LOWRANK=256) with optional fused combine gate."""
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    device = hyper_input_normed.device
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        gate = (
            torch.empty((0, hc), dtype=torch.float32, device=device)
            if inject_w is not None
            else None
        )
        return out, gate

    b0, b1, b_single = _get_t_buffers(device)
    if pingpong_slot is not None:
        cur = b0 if pingpong_slot == 0 else b1
        nxt = b1 if pingpong_slot == 0 else b0
        do_clear = True
    else:
        b_single.zero_()
        cur = b_single
        nxt = b_single
        do_clear = False

    has_gate = inject_w is not None
    gate_out = (
        torch.empty((rows, hc), dtype=torch.float32, device=device)
        if has_gate
        else cur
    )
    inject_ptr = inject_w if has_gate else w_down
    grid_n = (lowrank // 16) + (1 if has_gate else 0)

    _hc_mix_down_gate_kernel[(grid_n, 16)](
        hyper_input_normed,
        w_down,
        inject_ptr,
        cur,
        K=k,
        LOWRANK=lowrank,
        N_OUT=272,
        HC=hc,
        num_rows=rows,
        ROWS=16,
        BLOCK_N=16,
        BLOCK_K=128,
        SPLIT_K=16,
        HAS_GATE=has_gate,
        num_warps=2,
        num_stages=3,
    )
    _hc_mix_up_clear_kernel[(hs // 8,)](
        cur,
        nxt,
        w_up_perm,
        hyper_input_normed,
        out,
        gate_out,
        HS=hs,
        LOWRANK=lowrank,
        N_OUT=272,
        num_rows=rows,
        inv_hc=1.0 / hc,
        ROWS=16,
        HC=hc,
        BLOCK_J=8,
        BLOCK_R=128,
        HAS_GATE=has_gate,
        DO_CLEAR=do_clear,
        num_warps=4,
        num_stages=2,
    )
    return out, (gate_out if has_gate else None)


def mhc_w8_mode() -> str:
    v = os.environ.get("SGLANG_OPT_MHC_W8", "").strip().lower()
    if v in ("1", "u8_g16", "uint8_g16", "g16_asym"):
        return "u8_g16"
    if v in ("down_u8_g16", "down_only", "down"):
        return "down_u8_g16"
    if v in ("i8_g32", "int8_g32", "g32"):
        return "i8_g32"
    return ""


def quantize_mhc_weight_w8(
    w_bf16: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 mHC weight along K with transposed coalesced [G, N] scales."""
    N, K = w_bf16.shape
    if mode == "u8_g16":
        wf = w_bf16.float().view(N, K // 16, 16)
        z = wf.amin(dim=-1).to(torch.bfloat16)
        s = ((wf.amax(dim=-1) - z.float()) / 255.0).clamp(min=1e-12).to(torch.bfloat16)
        q = (
            ((wf - z.float().unsqueeze(-1)) / s.float().unsqueeze(-1))
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .view(N, K)
            .contiguous()
        )
        return q, s.t().contiguous(), z.t().contiguous()
    wf = w_bf16.float().view(N, K // 32, 32)
    s = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-12).to(torch.bfloat16)
    q = (
        (wf / s.float().unsqueeze(-1))
        .round()
        .clamp(-127, 127)
        .to(torch.int8)
        .view(N, K)
        .contiguous()
    )
    sT = s.t().contiguous()
    return q, sT, sT


def dequantize_mhc_weight_w8(
    w_q: torch.Tensor, w_sT: torch.Tensor, w_zT: torch.Tensor, mode: str
) -> torch.Tensor:
    N, K = w_q.shape
    if mode == "u8_g16":
        return (
            w_q.view(N, K // 16, 16).float() * w_sT.t().float().unsqueeze(-1)
            + w_zT.t().float().unsqueeze(-1)
        ).to(torch.bfloat16).view(N, K)
    return (
        w_q.view(N, K // 32, 32).float() * w_sT.t().float().unsqueeze(-1)
    ).to(torch.bfloat16).view(N, K)


def dequantize_mhc_w8_pair(pack: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    mode, wd_q, wd_sT, wd_zT, wu_q, wu_sT, wu_zT = pack
    qmode = "u8_g16" if mode in ("u8_g16", "down_u8_g16") else "i8_g32"
    wd = dequantize_mhc_weight_w8(wd_q, wd_sT, wd_zT, qmode)
    wu = wu_q if mode == "down_u8_g16" else dequantize_mhc_weight_w8(wu_q, wu_sT, wu_zT, qmode)
    return wd, wu


@triton.jit
def _hc_mix_down_gate_w8_kernel(
    x_ptr,
    w_q_ptr,
    w_sT_ptr,
    w_zT_ptr,
    inject_w_ptr,
    out_ptr,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    N_OUT: tl.constexpr,
    HC: tl.constexpr,
    num_rows,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
    GS: tl.constexpr,
    ASYM: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    n_base = pid_n * BLOCK_N
    offs_n_local = tl.arange(0, BLOCK_N)
    offs_n = n_base + offs_n_local
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)

    if HAS_GATE and n_base >= LOWRANK:
        mask_c = offs_n_local < HC
        for k0 in range(0, k_per_split, BLOCK_K):
            offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w = tl.load(
                inject_w_ptr + offs_n_local[:, None] * K + offs_k[None, :],
                mask=mask_c[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = tl.dot(x, tl.trans(w), acc)
        tl.atomic_add(
            out_ptr + offs_m[:, None] * N_OUT + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_c[None, :],
            sem="relaxed",
            scope="gpu",
        )
    else:
        g_per_bk: tl.constexpr = BLOCK_K // GS
        for k0 in range(0, k_per_split, BLOCK_K):
            k_abs = k_start + k0
            offs_k = k_abs + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            wq = tl.load(
                w_q_ptr + offs_n[:, None] * K + offs_k[None, :],
                eviction_policy="evict_first",
            )
            g0 = k_abs // GS
            og = g0 + tl.arange(0, g_per_bk)
            ws = tl.trans(
                tl.load(
                    w_sT_ptr + og[:, None] * LOWRANK + offs_n[None, :],
                    eviction_policy="evict_first",
                ).to(tl.float32)
            )
            if ASYM:
                wz = tl.trans(
                    tl.load(
                        w_zT_ptr + og[:, None] * LOWRANK + offs_n[None, :],
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                )
                w_deq = (
                    tl.reshape(wq.to(tl.float32), (BLOCK_N, g_per_bk, GS))
                    * ws[:, :, None]
                    + wz[:, :, None]
                ).to(tl.bfloat16)
            else:
                w_deq = (
                    tl.reshape(wq.to(tl.float32), (BLOCK_N, g_per_bk, GS))
                    * ws[:, :, None]
                ).to(tl.bfloat16)
            w_deq = tl.reshape(w_deq, (BLOCK_N, BLOCK_K))
            acc = tl.dot(x, tl.trans(w_deq), acc)
        tl.atomic_add(
            out_ptr + offs_m[:, None] * N_OUT + offs_n[None, :],
            acc,
            mask=mask_m[:, None],
            sem="relaxed",
            scope="gpu",
        )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _hc_mix_up_clear_w8_kernel(
    t_raw_ptr,
    clear_ptr,
    w_q_ptr,
    w_sT_ptr,
    w_zT_ptr,
    x_ptr,
    out_ptr,
    gate_ptr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    N_OUT: tl.constexpr,
    num_rows,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_GATE: tl.constexpr,
    DO_CLEAR: tl.constexpr,
    GS: tl.constexpr,
    ASYM: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    offs_j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_g = tl.arange(0, HC)
    offs_jg = pid * (BLOCK_J * HC) + tl.arange(0, BLOCK_J * HC)
    N_UP: tl.constexpr = HS * HC

    if DO_CLEAR:
        z_start = pid * 128
        if z_start < ROWS * N_OUT:
            offs_z = z_start + tl.arange(0, 128)
            tl.store(clear_ptr + offs_z, 0.0, mask=offs_z < ROWS * N_OUT)

    if HAS_GATE and pid == 0:
        offs_c = tl.arange(0, HC)
        g = tl.load(
            t_raw_ptr + offs_m[:, None] * N_OUT + (LOWRANK + offs_c)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        tl.store(
            gate_ptr + offs_m[:, None] * HC + offs_c[None, :],
            2.0 * tl.sigmoid(g * inv_hc),
            mask=mask_m[:, None],
        )

    acc = tl.zeros((ROWS, BLOCK_J * HC), dtype=tl.float32)
    g_per_br: tl.constexpr = BLOCK_R // GS
    for r0 in tl.static_range(0, LOWRANK, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        a = tl.load(t_raw_ptr + offs_m[:, None] * N_OUT + offs_r[None, :]) * inv_hc
        t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
        wq = tl.load(
            w_q_ptr + offs_jg[:, None] * LOWRANK + offs_r[None, :],
            eviction_policy="evict_first",
        )
        g0 = r0 // GS
        og = g0 + tl.arange(0, g_per_br)
        ws = tl.trans(
            tl.load(
                w_sT_ptr + og[:, None] * N_UP + offs_jg[None, :],
                eviction_policy="evict_first",
            ).to(tl.float32)
        )
        if ASYM:
            wz = tl.trans(
                tl.load(
                    w_zT_ptr + og[:, None] * N_UP + offs_jg[None, :],
                    eviction_policy="evict_first",
                ).to(tl.float32)
            )
            w_deq = (
                tl.reshape(wq.to(tl.float32), (BLOCK_J * HC, g_per_br, GS))
                * ws[:, :, None]
                + wz[:, :, None]
            ).to(tl.bfloat16)
        else:
            w_deq = (
                tl.reshape(wq.to(tl.float32), (BLOCK_J * HC, g_per_br, GS))
                * ws[:, :, None]
            ).to(tl.bfloat16)
        w_deq = tl.reshape(w_deq, (BLOCK_J * HC, BLOCK_R))
        acc = tl.dot(t, tl.trans(w_deq), acc)

    gate = tl.sigmoid(tl.reshape(acc, (ROWS, BLOCK_J, HC)))
    xg = tl.load(
        x_ptr
        + offs_m[:, None, None] * (HC * HS)
        + offs_g[None, :, None] * HS
        + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * tl.trans(xg, (0, 2, 1)), axis=2) * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def fused_hc_mix_2k_w8(
    hyper_input_normed: torch.Tensor,
    w8_pack: tuple,
    hc: int,
    hs: int,
    inject_w: torch.Tensor | None = None,
    pingpong_slot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Two-kernel split-K W8A16 HC mix (u8_g16 or i8_g32) with Blackwell PDL + coalesced scales."""
    mode, wd_q, wd_sT, wd_zT, wu_q, wu_sT, wu_zT = w8_pack
    rows, k = hyper_input_normed.shape
    lowrank = wd_q.shape[0]
    device = hyper_input_normed.device
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        gate = (
            torch.empty((0, hc), dtype=torch.float32, device=device)
            if inject_w is not None
            else None
        )
        return out, gate

    b0, b1, b_single = _get_t_buffers(device)
    if pingpong_slot is not None:
        cur = b0 if pingpong_slot == 0 else b1
        nxt = b1 if pingpong_slot == 0 else b0
        do_clear = True
    else:
        b_single.zero_()
        cur = b_single
        nxt = b_single
        do_clear = False

    has_gate = inject_w is not None
    gate_out = (
        torch.empty((rows, hc), dtype=torch.float32, device=device)
        if has_gate
        else cur
    )
    inject_ptr = inject_w if has_gate else hyper_input_normed
    is_asym = mode in ("u8_g16", "down_u8_g16")
    gs = 16 if is_asym else 32
    use_pdl = torch.cuda.get_device_capability(device)[0] >= 9
    pdl_kw = {"USE_GDC": True, "launch_pdl": True} if use_pdl else {"USE_GDC": False}
    grid_n = (lowrank // 32) + (1 if has_gate else 0)

    _hc_mix_down_gate_w8_kernel[(grid_n, 16)](
        hyper_input_normed,
        wd_q,
        wd_sT,
        wd_zT,
        inject_ptr,
        cur,
        K=k,
        LOWRANK=lowrank,
        N_OUT=272,
        HC=hc,
        num_rows=rows,
        ROWS=16,
        BLOCK_N=32,
        BLOCK_K=128,
        SPLIT_K=16,
        HAS_GATE=has_gate,
        GS=gs,
        ASYM=is_asym,
        num_warps=4,
        num_stages=3,
        **pdl_kw,
    )
    if mode == "down_u8_g16":
        _hc_mix_up_clear_kernel[(hs // 8,)](
            cur,
            nxt,
            wu_q,
            hyper_input_normed,
            out,
            gate_out,
            HS=hs,
            LOWRANK=lowrank,
            N_OUT=272,
            num_rows=rows,
            inv_hc=1.0 / hc,
            ROWS=16,
            HC=hc,
            BLOCK_J=8,
            BLOCK_R=128,
            HAS_GATE=has_gate,
            DO_CLEAR=do_clear,
            num_warps=4,
            num_stages=2,
        )
    else:
        _hc_mix_up_clear_w8_kernel[(hs // 16,)](
            cur,
            nxt,
            wu_q,
            wu_sT,
            wu_zT,
            hyper_input_normed,
            out,
            gate_out,
            HS=hs,
            LOWRANK=lowrank,
            N_OUT=272,
            num_rows=rows,
            inv_hc=1.0 / hc,
            ROWS=16,
            HC=hc,
            BLOCK_J=16,
            BLOCK_R=256,
            HAS_GATE=has_gate,
            DO_CLEAR=do_clear,
            GS=gs,
            ASYM=is_asym,
            num_warps=8,
            num_stages=2,
            **pdl_kw,
        )
    return out, (gate_out if has_gate else None)
