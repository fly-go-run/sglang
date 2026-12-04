// Fused small-M MoE pre-Marlin front-end and shared-expert gate_up+SiLU for
// Qwen4-35B-A3B (H=2048, E=256, topk=8, block_size=8, shared_inter=512).
//
// 1. router_gemm_bf16_k2048_e256_kernel:
//    [M, 2048] bf16 @ [256, 2048]^T bf16 -> [M, 256] fp32 (128 CTAs x 256 threads).
//    Single-wave streaming read of 1.0 MiB router weights with PDL trigger.
// 2. fused_route_topk_align_e256_k8_b8_kernel:
//    1 CTA x 256 threads (8 warps): PDL wait -> exact route_warp FP32 softmax +
//    top-8 + renormalize -> 256-thread expert histogram/scan/scatter directly
//    into Marlin sorted_token_ids, expert_ids, num_tokens_post_padded([tot, 0]).
// 3. shared_gate_up_silu_bf16_k2048_n512_kernel:
//    [M, 2048] bf16 @ [1024, 2048]^T bf16 + SiLU_and_mul -> [M, 512] bf16.
//    128 CTAs x 256 threads (4 gate/up pairs per CTA, single wave on 170 SMs).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang::moe::qwen4_opt {

namespace ptx {
__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
}  // namespace ptx

__device__ __forceinline__ void unpack_u4_bf16_to_f8(uint4 v, float (&out)[8]) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  out[0] = f0.x; out[1] = f0.y;
  out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y;
  out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ float dot8_u4_f8(uint4 a, const float (&wf)[8]) {
  const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x));
  const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.y));
  const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.z));
  const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.w));
  float s = a0.x * wf[0];
  s = fmaf(a0.y, wf[1], s);
  s = fmaf(a1.x, wf[2], s);
  s = fmaf(a1.y, wf[3], s);
  s = fmaf(a2.x, wf[4], s);
  s = fmaf(a2.y, wf[5], s);
  s = fmaf(a3.x, wf[6], s);
  s = fmaf(a3.y, wf[7], s);
  return s;
}

__device__ __forceinline__ uint32_t order_key(float x) {
  const uint32_t u = __float_as_uint(x);
  return u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u);
}

__device__ __forceinline__ float key_to_float(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

inline constexpr float kLog2e = 1.4426950408889634f;
inline constexpr uint32_t kKeyTaken = 0u;

__device__ __forceinline__ float softmax_exp(float x, float mx) {
  return ptx::ex2_approx_ftz((x - mx) * kLog2e);
}

__device__ __forceinline__ void sort8_desc(uint32_t (&a)[8]) {
  auto cmp = [](uint32_t& x, uint32_t& y) {
    uint32_t hi = x >= y ? x : y;
    uint32_t lo = x >= y ? y : x;
    x = hi;
    y = lo;
  };
  // Optimal 19-comparator Batcher odd-even descending sort network for 8 items.
  cmp(a[0], a[1]); cmp(a[2], a[3]); cmp(a[4], a[5]); cmp(a[6], a[7]);
  cmp(a[0], a[2]); cmp(a[1], a[3]); cmp(a[4], a[6]); cmp(a[5], a[7]);
  cmp(a[1], a[2]); cmp(a[5], a[6]);
  cmp(a[0], a[4]); cmp(a[1], a[5]); cmp(a[2], a[6]); cmp(a[3], a[7]);
  cmp(a[2], a[4]); cmp(a[3], a[5]);
  cmp(a[1], a[2]); cmp(a[3], a[4]); cmp(a[5], a[6]);
}

// ---- Kernel 1: Router GEMM [M, 2048] bf16 @ [256, 2048]^T bf16 -> [M, 256] fp32 ----
struct RouterGemmParams {
  const __nv_bfloat16* __restrict__ x;
  const __nv_bfloat16* __restrict__ w;
  float* __restrict__ logits;
  uint32_t m;
};

template <uint32_t kMaxM>
__global__ __launch_bounds__(256) void router_gemm_bf16_k2048_e256_kernel(
    const __grid_constant__ RouterGemmParams p) {
  using namespace device;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = tid & 31u;
  const uint32_t m = p.m;

  // Preload both expert weight vectors while PDL primary (hc_mix) finishes.
  const uint32_t e0 = blockIdx.x * 2u;
  const uint4 w0_vec = ptx::ld_cs_u4(p.w + static_cast<int64_t>(e0) * 2048 + tid * 8);
  const uint4 w1_vec = ptx::ld_cs_u4(p.w + static_cast<int64_t>(e0 + 1u) * 2048 + tid * 8);
  float wf0[8], wf1[8];
  unpack_u4_bf16_to_f8(w0_vec, wf0);
  unpack_u4_bf16_to_f8(w1_vec, wf1);

  PDLWaitPrimary<true>();

  __shared__ float smem0[8][kMaxM];
  __shared__ float smem1[8][kMaxM];

#pragma unroll
  for (uint32_t r = 0; r < kMaxM; ++r) {
    if (r < m) {
      const uint4 x_vec = *reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(r) * 2048 + tid * 8);
      float acc0 = warp::reduce_sum(dot8_u4_f8(x_vec, wf0));
      float acc1 = warp::reduce_sum(dot8_u4_f8(x_vec, wf1));
      if (lane_id == 0) {
        smem0[warp_id][r] = acc0;
        smem1[warp_id][r] = acc1;
      }
    }
  }
  __syncthreads();
  if (tid < m) {
    p.logits[static_cast<int64_t>(tid) * 256 + e0] =
        smem0[0][tid] + smem0[1][tid] + smem0[2][tid] + smem0[3][tid] +
        smem0[4][tid] + smem0[5][tid] + smem0[6][tid] + smem0[7][tid];
    p.logits[static_cast<int64_t>(tid) * 256 + e0 + 1u] =
        smem1[0][tid] + smem1[1][tid] + smem1[2][tid] + smem1[3][tid] +
        smem1[4][tid] + smem1[5][tid] + smem1[6][tid] + smem1[7][tid];
  }

  PDLTriggerSecondary<true>();
}

// ---- Kernel 2: Fused Softmax + Top-8 + Renorm + Marlin Block Align (E=256, K=8, B=8) ----
struct RouteAlignParams {
  const float* __restrict__ logits;          // [M, 256] fp32
  float* __restrict__ topk_weights;          // [M, 8] fp32
  int32_t* __restrict__ topk_ids;            // [M, 8] int32
  int32_t* __restrict__ sorted_token_ids;    // [M * 8 * 8] int32
  int32_t* __restrict__ expert_ids;          // [M * 8] int32
  int32_t* __restrict__ num_tokens_post_pad; // [2] int32 ([padded_tokens, 0])
  uint32_t m;
  float scale;
  bool apply_scale;
};

__global__ __launch_bounds__(256) void fused_route_topk_align_e256_k8_b8_kernel(
    const __grid_constant__ RouteAlignParams p) {
  using namespace device;
  constexpr uint32_t E = 256;
  constexpr uint32_t K = 8;
  constexpr uint32_t L = 8;        // E / 32
  constexpr uint32_t kPitch = 12;  // conflict-free stride for L=8

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = tid & 31u;
  const uint32_t m = p.m;
  const uint32_t numel = m * K;

  __shared__ float s_val[8][32 * kPitch];
  __shared__ uint32_t s_key[8][32 * kPitch];
  __shared__ int32_t s_topk_ids[128];
  __shared__ uint32_t s_cnt[E];
  __shared__ uint32_t s_blk_off[E];
  __shared__ uint32_t s_rank[128];
  __shared__ uint32_t s_warp_tot[8];

  // Pre-zero expert counts while waiting for PDL primary (router GEMM).
  s_cnt[tid] = 0u;

  PDLWaitPrimary<true>();

  // Phase 1: Exact route_warp softmax + top-8 + renormalize (1 warp per token, loop if M > 8).
  for (uint32_t token = warp_id; token < m; token += 8u) {
    const float* row = p.logits + static_cast<int64_t>(token) * E + lane_id * L;
    const float4 v0 = *reinterpret_cast<const float4*>(row);
    const float4 v1 = *reinterpret_cast<const float4*>(row + 4);
    float val[L] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint32_t key[L];

#pragma unroll
    for (uint32_t j = 0; j < L; ++j) {
      float b = (val[j] == val[j]) ? (val[j] + 0.0f) : -1e30f;
      key[j] = order_key(b);
      s_val[warp_id][lane_id * kPitch + j] = val[j];
      s_key[warp_id][lane_id * kPitch + j] = key[j];
    }

    sort8_desc(key);

    uint32_t my_key = 0u, my_lane = 0u, my_run = 0u;
    uint32_t top_key = 0u, prev_key = 0u, prev_lane = 32u, run = 0u;
#pragma unroll
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t mxk = warp::reduce_max(key[0]);
      const uint32_t winner = warp::reduce_min(key[0] == mxk ? lane_id : 32u);
      const bool pop = (lane_id == winner);
#pragma unroll
      for (uint32_t i = 0; i + 1 < L; ++i) {
        key[i] = pop ? key[i + 1] : key[i];
      }
      key[L - 1] = pop ? kKeyTaken : key[L - 1];
      run = (mxk == prev_key && winner == prev_lane) ? (run + 1u) : 0u;
      prev_key = mxk;
      prev_lane = winner;
      if (lane_id == k) {
        my_key = mxk;
        my_lane = winner;
        my_run = run;
      }
      if (k == 0) top_key = mxk;
    }

    __syncwarp();
    uint32_t expert = 0u;
    float w = 0.0f;
    if (lane_id < K) {
      uint32_t hits = 0u;
#pragma unroll
      for (uint32_t j = 0; j < L; ++j) {
        hits |= (s_key[warp_id][my_lane * kPitch + j] == my_key ? 1u : 0u) << j;
      }
      for (uint32_t r = 0; r < my_run; ++r) {
        hits &= hits - 1u;
      }
      const uint32_t j = static_cast<uint32_t>(__ffs(static_cast<int>(hits)) - 1);
      expert = my_lane * L + j;
      w = softmax_exp(s_val[warp_id][my_lane * kPitch + j], key_to_float(top_key));
    }

    const float sum = warp::reduce_sum<1, 8>(w);
    const float norm = (sum > 0.0f) ? sum : 1.0f;
    w = ptx::div_full(w, norm);
    if (p.apply_scale) w *= p.scale;

    if (lane_id < K) {
      p.topk_weights[token * K + lane_id] = w;
      p.topk_ids[token * K + lane_id] = static_cast<int32_t>(expert);
      s_topk_ids[token * K + lane_id] = static_cast<int32_t>(expert);
    }
  }

  __syncthreads();

  // Phase 2: Exact Marlin block alignment (E=256, block_size=8, inactive_prefix_count=0).
  if (tid < numel) {
    const int32_t e = s_topk_ids[tid];
    s_rank[tid] = atomicAdd(&s_cnt[e], 1u);
  }
  __syncthreads();

  const uint32_t c = s_cnt[tid];
  const uint32_t blk = (c + 7u) >> 3;

  // 256-element exclusive prefix sum of blk across 8 warps.
  uint32_t scan = blk;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t n = __shfl_up_sync(0xffffffffu, scan, off);
    if (lane_id >= static_cast<uint32_t>(off)) scan += n;
  }
  if (lane_id == 31u) {
    s_warp_tot[warp_id] = scan;
  }
  __syncthreads();
  if (warp_id == 0u) {
    uint32_t wt = (lane_id < 8u) ? s_warp_tot[lane_id] : 0u;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, wt, off);
      if (lane_id >= static_cast<uint32_t>(off)) wt += n;
    }
    if (lane_id < 8u) s_warp_tot[lane_id] = wt;
  }
  __syncthreads();

  const uint32_t warp_base = (warp_id == 0u) ? 0u : s_warp_tot[warp_id - 1u];
  const uint32_t blk_off = warp_base + scan - blk;
  s_blk_off[tid] = blk_off;

  if (tid == 0u) {
    const uint32_t total_blocks = s_warp_tot[7];
    p.num_tokens_post_pad[0] = static_cast<int32_t>(total_blocks * 8u);
    p.num_tokens_post_pad[1] = 0;  // inactive_prefix_count = 0
  }

  const uint4 pad4 = make_uint4(numel, numel, numel, numel);
  for (uint32_t b = 0; b < blk; ++b) {
    const uint32_t bi = blk_off + b;
    p.expert_ids[bi] = static_cast<int32_t>(tid);
    reinterpret_cast<uint4*>(p.sorted_token_ids)[bi * 2u] = pad4;
    reinterpret_cast<uint4*>(p.sorted_token_ids)[bi * 2u + 1u] = pad4;
  }
  __syncthreads();

  if (tid < numel) {
    const int32_t e = s_topk_ids[tid];
    p.sorted_token_ids[s_blk_off[e] * 8u + s_rank[tid]] = static_cast<int32_t>(tid);
  }

  PDLTriggerSecondary<true>();
}

// ---- Kernel 3: Fused Shared Expert gate_up_proj [M,2048]@[1024,2048]^T + SiLU_and_mul -> [M,512] ----
struct SharedGateUpSiluParams {
  const __nv_bfloat16* __restrict__ x;    // [M, 2048]
  const __nv_bfloat16* __restrict__ w;    // [1024, 2048] (first 512 = gate, next 512 = up)
  __nv_bfloat16* __restrict__ out;        // [M, 512]
  uint32_t m;
};

template <uint32_t kMaxM>
__global__ __launch_bounds__(128) void shared_gate_up_silu_bf16_k2048_n512_kernel(
    const __grid_constant__ SharedGateUpSiluParams p) {
  using namespace device;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = tid & 31u;
  const uint32_t m = p.m;
  const uint32_t col = blockIdx.x;
  const int64_t col_off = tid * 16;

  // Preload 16 gate + 16 up weights before PDLWaitPrimary!
  const uint4 wg0 = ptx::ld_cs_u4(p.w + static_cast<int64_t>(col) * 2048 + col_off);
  const uint4 wg1 = ptx::ld_cs_u4(p.w + static_cast<int64_t>(col) * 2048 + col_off + 8);
  const uint4 wu0 = ptx::ld_cs_u4(p.w + static_cast<int64_t>(col + 512u) * 2048 + col_off);
  const uint4 wu1 = ptx::ld_cs_u4(p.w + static_cast<int64_t>(col + 512u) * 2048 + col_off + 8);
  float wgf0[8], wgf1[8], wuf0[8], wuf1[8];
  unpack_u4_bf16_to_f8(wg0, wgf0); unpack_u4_bf16_to_f8(wg1, wgf1);
  unpack_u4_bf16_to_f8(wu0, wuf0); unpack_u4_bf16_to_f8(wu1, wuf1);

  PDLWaitPrimary<true>();

  __shared__ float s_g[4][kMaxM];
  __shared__ float s_u[4][kMaxM];
#pragma unroll
  for (uint32_t r = 0; r < kMaxM; ++r) {
    if (r < m) {
      const __nv_bfloat16* xptr = p.x + static_cast<int64_t>(r) * 2048 + col_off;
      const uint4 x0 = *reinterpret_cast<const uint4*>(xptr);
      const uint4 x1 = *reinterpret_cast<const uint4*>(xptr + 8);
      float ag = warp::reduce_sum(dot8_u4_f8(x0, wgf0) + dot8_u4_f8(x1, wgf1));
      float au = warp::reduce_sum(dot8_u4_f8(x0, wuf0) + dot8_u4_f8(x1, wuf1));
      if (lane_id == 0u) {
        s_g[warp_id][r] = ag;
        s_u[warp_id][r] = au;
      }
    }
  }
  __syncthreads();
  if (tid < m) {
    float g = s_g[0][tid] + s_g[1][tid] + s_g[2][tid] + s_g[3][tid];
    float u = s_u[0][tid] + s_u[1][tid] + s_u[2][tid] + s_u[3][tid];
    float silu_g = g / (1.0f + __expf(-g));
    p.out[static_cast<int64_t>(tid) * 512 + col] = __float2bfloat16_rn(silu_g * u);
  }
  PDLTriggerSecondary<true>();
}

struct Qwen4MoeOpt {
  static void router_topk_align(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView sorted_token_ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_tokens_post_pad,
      float scale,
      bool apply_scale) {
    using namespace host;
    SymbolicSize m{"m"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 2048}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({256, 2048}).with_dtype<bf16_t>().with_device(dev).verify(w);
    TensorMatcher({m, 256}).with_dtype<fp32_t>().with_device(dev).verify(logits);
    TensorMatcher({m, 8}).with_dtype<fp32_t>().with_device(dev).verify(topk_weights);
    TensorMatcher({m, 8}).with_dtype<int32_t>().with_device(dev).verify(topk_ids);
    const uint32_t m_val = static_cast<uint32_t>(m.unwrap());
    CHECK_HOST(m_val >= 1 && m_val <= 16) << "router_topk_align expects 1 <= M <= 16";

    const RouterGemmParams gp{
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(w.data_ptr()),
        static_cast<float*>(logits.data_ptr()),
        m_val,
    };
    if (m_val <= 8) {
      LaunchKernel(128, 256, dev.unwrap()).enable_pdl(true)(router_gemm_bf16_k2048_e256_kernel<8>, gp);
    } else {
      LaunchKernel(128, 256, dev.unwrap()).enable_pdl(true)(router_gemm_bf16_k2048_e256_kernel<16>, gp);
    }

    const RouteAlignParams rp{
        static_cast<const float*>(logits.data_ptr()),
        static_cast<float*>(topk_weights.data_ptr()),
        static_cast<int32_t*>(topk_ids.data_ptr()),
        static_cast<int32_t*>(sorted_token_ids.data_ptr()),
        static_cast<int32_t*>(expert_ids.data_ptr()),
        static_cast<int32_t*>(num_tokens_post_pad.data_ptr()),
        m_val,
        scale,
        apply_scale,
    };
    LaunchKernel(1, 256, dev.unwrap()).enable_pdl(true)(fused_route_topk_align_e256_k8_b8_kernel, rp);
  }

  static void shared_gate_up_silu(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView out) {
    using namespace host;
    SymbolicSize m{"m"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 2048}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({1024, 2048}).with_dtype<bf16_t>().with_device(dev).verify(w);
    TensorMatcher({m, 512}).with_dtype<bf16_t>().with_device(dev).verify(out);
    const uint32_t m_val = static_cast<uint32_t>(m.unwrap());
    CHECK_HOST(m_val >= 1 && m_val <= 16) << "shared_gate_up_silu expects 1 <= M <= 16";

    const SharedGateUpSiluParams sp{
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(w.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        m_val,
    };
    if (m_val <= 8) {
      LaunchKernel(512, 128, dev.unwrap()).enable_pdl(true)(shared_gate_up_silu_bf16_k2048_n512_kernel<8>, sp);
    } else {
      LaunchKernel(512, 128, dev.unwrap()).enable_pdl(true)(shared_gate_up_silu_bf16_k2048_n512_kernel<16>, sp);
    }
  }
};

}  // namespace sglang::moe::qwen4_opt
