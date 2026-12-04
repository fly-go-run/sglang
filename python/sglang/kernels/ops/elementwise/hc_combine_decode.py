"""Separate HC gate preparation and combine, with optional next-branch norm.

The decode specialization accepts four branches of 2560 BF16 values. Gate
partials belong to each invocation, so overlapping sublayers never reuse them.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _jit_module():
    return load_jit(
        "hc_combine_decode",
        cuda_files=["elementwise/hc_combine_decode.cuh"],
        cuda_wrappers=[
            ("gate", "HcCombineDecode::gate"),
            ("apply", "HcCombineDecode::apply"),
            ("apply_norm", "HcCombineNormDecode<2>::run"),
            ("apply_2048", "HcCombineGate2048::apply"),
            ("apply_norm_2048", "HcCombineGate2048::apply_norm"),
            ("apply_2048_from_moe", "HcCombineGate2048FromMoe::apply"),
            ("apply_norm_2048_from_moe", "HcCombineGate2048FromMoe::apply_norm"),
        ],
    )


def hc_combine_gate(normed: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    partials = torch.empty(
        (normed.shape[0], 8, 4), device=normed.device, dtype=torch.float32
    )
    _jit_module().gate(normed, weight, partials)
    return partials


def hc_combine_apply(
    block: torch.Tensor, residual: torch.Tensor, partials: torch.Tensor
) -> torch.Tensor:
    combined = torch.empty_like(residual)
    _jit_module().apply(block, residual, partials, combined)
    return combined


def hc_combine_apply_norm(
    block: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    _jit_module().apply_norm(
        block, residual, partials, weight, combined, normalized, eps
    )
    return combined, normalized


def hc_combine_apply_2048(
    block: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor
) -> torch.Tensor:
    combined = torch.empty_like(residual)
    _jit_module().apply_2048(block, residual, gates, combined)
    return combined


def hc_combine_apply_norm_2048(
    block: torch.Tensor,
    residual: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    _jit_module().apply_norm_2048(
        block, residual, gates, weight, combined, normalized, eps
    )
    return combined, normalized


def hc_combine_apply_2048_from_moe(
    routed_per_topk: torch.Tensor,
    shared_output: torch.Tensor,
    hidden_states: torch.Tensor,
    shared_gate_w: torch.Tensor,
    residual: torch.Tensor,
    gates: torch.Tensor,
    routed_scale: float = 1.0,
) -> torch.Tensor:
    combined = torch.empty_like(residual)
    _jit_module().apply_2048_from_moe(
        routed_per_topk,
        shared_output,
        hidden_states,
        shared_gate_w,
        residual,
        gates,
        combined,
        float(routed_scale),
    )
    return combined


def hc_combine_apply_norm_2048_from_moe(
    routed_per_topk: torch.Tensor,
    shared_output: torch.Tensor,
    hidden_states: torch.Tensor,
    shared_gate_w: torch.Tensor,
    residual: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    routed_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    _jit_module().apply_norm_2048_from_moe(
        routed_per_topk,
        shared_output,
        hidden_states,
        shared_gate_w,
        residual,
        gates,
        weight,
        combined,
        normalized,
        float(routed_scale),
        float(eps),
    )
    return combined, normalized
