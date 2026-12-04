"""Fused Qwen4-35B-A3B MoE pre-Marlin front-end and shared-expert gate_up+SiLU."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _jit_module():
    return load_jit(
        "fused_router_align_qwen4",
        cuda_files=["moe/fused_router_align_qwen4.cuh"],
        cuda_wrappers=[
            ("router_topk_align", "sglang::moe::qwen4_opt::Qwen4MoeOpt::router_topk_align"),
            ("shared_gate_up_silu", "sglang::moe::qwen4_opt::Qwen4MoeOpt::shared_gate_up_silu"),
        ],
    )


def fused_router_topk_align_qwen4(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    routed_scaling_factor: float = 1.0,
    apply_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run router GEMM + softmax/top-8/renorm + Marlin block_size=8 align in 2 PDL launches.

    Returns (router_logits, topk_weights, topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded).
    """
    m = hidden_states.shape[0]
    dev = hidden_states.device
    numel = m * 8
    logits = torch.empty((m, 256), dtype=torch.float32, device=dev)
    topk_weights = torch.empty((m, 8), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((m, 8), dtype=torch.int32, device=dev)
    # Upper bound on padded blocks for block_size=8: at most numel blocks (numel * 8 padded slots).
    sorted_token_ids = torch.empty((numel * 8,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((numel,), dtype=torch.int32, device=dev)
    num_tokens_post_padded = torch.empty((2,), dtype=torch.int32, device=dev)
    _jit_module().router_topk_align(
        hidden_states,
        gate_weight,
        logits,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        float(routed_scaling_factor),
        bool(apply_scale),
    )
    return (
        logits,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
    )


def shared_gate_up_silu_qwen4(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
) -> torch.Tensor:
    """Fused BF16 [M, 2048] @ [1024, 2048]^T + SiLU_and_mul -> [M, 512] BF16."""
    m = hidden_states.shape[0]
    out = torch.empty((m, 512), dtype=torch.bfloat16, device=hidden_states.device)
    _jit_module().shared_gate_up_silu(hidden_states, gate_up_weight, out)
    return out
