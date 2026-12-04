#pragma once
#include "hc_combine.cuh"

namespace sglang {
// Expose the existing two stock stages separately; all arithmetic is unchanged.
struct HcCombineDecode {
  static void gate(tvm::ffi::TensorView normed, tvm::ffi::TensorView weight, tvm::ffi::TensorView partials) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 10240}).with_dtype<bf16_t>().with_device(dev).verify(normed);
    TensorMatcher({4, 10240}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({m, 8, 4}).with_dtype<fp32_t>().with_device(dev).verify(partials);
    const HcCombineSplitParams params{
        .block_output = nullptr,
        .residual = nullptr,
        .normed_residual = normed.data_ptr(),
        .inject_weight = weight.data_ptr(),
        .output = nullptr,
        .partials = static_cast<float*>(partials.data_ptr())};
    LaunchKernel(dim3(m.unwrap(), 32, 1), 32, dev.unwrap())
        .enable_pdl(true)(hc_combine_gate_kernel<4, 2560, true, bf16_t>, params);
  }
  static void apply(
      tvm::ffi::TensorView block,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 2560}).with_dtype<bf16_t>().with_device(dev).verify(block);
    TensorMatcher({m, 10240}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(out);
    TensorMatcher({m, 8, 4}).with_dtype<fp32_t>().with_device(dev).verify(partials);
    const HcCombineSplitParams params{
        .block_output = block.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = nullptr,
        .inject_weight = nullptr,
        .output = out.data_ptr(),
        .partials = static_cast<float*>(partials.data_ptr())};
    LaunchKernel(dim3(m.unwrap(), 8, 1), 160, dev.unwrap())
        .enable_pdl(true)(hc_combine_apply_kernel<4, 2560, true, bf16_t>, params);
  }
};
struct HcCombineNormDecodeParams {
  const bf16_t* block;
  const bf16_t* residual;
  const float* partials;
  const bf16_t* weight;
  bf16_t* combined;
  bf16_t* normalized;
  float eps;
};

template <int kParts>
__global__
__launch_bounds__(160) void hc_combine_norm_decode_kernel(const HcCombineNormDecodeParams __grid_constant__ params) {
  using namespace device;
  using BFloat16x2 = packed_t<bf16_t>;
  using Storage = AlignedVector<BFloat16x2, 8>;
  constexpr uint32_t kThreads = 160;
  constexpr uint32_t kWarps = 5;
  static_assert(kThreads % kParts == 0);
  const uint32_t row = blockIdx.x / (4 * kParts);
  const uint32_t branch = (blockIdx.x / kParts) % 4;
  const uint32_t part = blockIdx.x % kParts;
  const uint32_t tid = threadIdx.x;
  const auto gmem = tile::Memory<Storage>::cta(kThreads);
  const auto residual = params.residual + (row * 4 + branch) * 2560;
  const auto block_output = params.block + row * 2560;
  const auto norm_weight = params.weight + branch * 2560;
  __shared__ float warp_sums[kWarpThreads];
  PDLWaitPrimary<true>();
  float total = 0.0f;
#pragma unroll
  for (uint32_t split = 0; split < 8; ++split)
    total += params.partials[(row * 8 + split) * 4 + branch];
  const float gate = 2.0f / (1.0f + math::exp(-total / 4));
  const auto residual_values = gmem.load(residual, 0);
  const auto block_values = gmem.load(block_output, 0);
  const auto weight_values = gmem.load(norm_weight, 0);
  Storage combined;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [rx, ry] = cast<fp32x2_t>(residual_values[i]);
    const auto [yx, yy] = cast<fp32x2_t>(block_values[i]);
    // Match the stock apply's FMA and its BF16 store before normalization.
    combined[i] = cast<BFloat16x2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
  }
  float sum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto [x, y] = cast<fp32x2_t>(combined[i]);
    sum += x * x + y * y;
  }
  sum = warp::reduce_sum(sum);
  const auto warp_id = tid / kWarpThreads;
  warp_sums[warp_id] = sum;
  __syncthreads();
  if (warp_id == 0) {
    const auto local_sum = tid < kWarps ? warp_sums[tid] : 0.0f;
    sum = warp::reduce_sum(local_sum);
    warp_sums[tid] = math::rsqrt(sum / 2560 + params.eps);
  }
  __syncthreads();
  const float inv_rms = warp_sums[warp_id];
  if (tid >= part * (kThreads / kParts) && tid < (part + 1) * (kThreads / kParts)) {
    Storage normalized;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const auto [x, y] = cast<fp32x2_t>(combined[i]);
      const auto [wx, wy] = cast<fp32x2_t>(weight_values[i]);
      normalized[i] = cast<BFloat16x2>(fp32x2_t{x * inv_rms * (1.0f + wx), y * inv_rms * (1.0f + wy)});
    }
    gmem.store(params.combined + (row * 4 + branch) * 2560, combined, 0);
    gmem.store(params.normalized + (row * 4 + branch) * 2560, normalized, 0);
  }
  PDLTriggerSecondary<true>();
}

template <int kParts>
struct HcCombineNormDecode {
  static void
  run(tvm::ffi::TensorView block,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView combined,
      tvm::ffi::TensorView normalized,
      float eps) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 2560}).with_dtype<bf16_t>().with_device(dev).verify(block);
    TensorMatcher({m, 10240})
        .with_dtype<bf16_t>()
        .with_device(dev)
        .verify(residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({10240}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({m, 8, 4}).with_dtype<fp32_t>().with_device(dev).verify(partials);
    CHECK_HOST(m.unwrap() > 0 && m.unwrap() <= 4);
    const HcCombineNormDecodeParams p{
        static_cast<const bf16_t*>(block.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(partials.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<bf16_t*>(combined.data_ptr()),
        static_cast<bf16_t*>(normalized.data_ptr()),
        eps};
    LaunchKernel(m.unwrap() * 4 * kParts, 160, dev.unwrap()).enable_pdl(true)(hc_combine_norm_decode_kernel<kParts>, p);
  }
};

struct HcCombineGate2048Params {
  const bf16_t* block;
  const bf16_t* residual;
  const float* gates;       // [M, 4] precomputed 2*sigmoid(dot/4)
  const bf16_t* weight;     // [8192] or nullptr
  bf16_t* combined;         // [M, 8192]
  bf16_t* normalized;       // [M, 8192] or nullptr
  float eps;
};

template <bool kWithNorm>
__global__ __launch_bounds__(128) void hc_combine_gate_2048_kernel(
    const HcCombineGate2048Params __grid_constant__ params) {
  using namespace device;
  using BFloat16x2 = packed_t<bf16_t>;
#if SGL_ARCH_BLACKWELL_OR_GREATER
  using Storage = AlignedVector<BFloat16x2, 8>;  // 16 bf16 = 32B per thread
  constexpr uint32_t kNumLoads = 1;
#else
  using Storage = AlignedVector<BFloat16x2, 4>;  // 8 bf16 = 16B per thread
  constexpr uint32_t kNumLoads = 2;
#endif
  constexpr uint32_t kVecPairs = kNumLoads == 1 ? 8 : 4;
  constexpr uint32_t kThreads = 128;
  constexpr uint32_t kWarps = 4;

  const uint32_t bid = blockIdx.x;
  const uint32_t row = bid >> 2;
  const uint32_t branch = bid & 3;
  const uint32_t tid = threadIdx.x;
  const auto gmem = tile::Memory<Storage>::cta(kThreads);

  PDLWaitPrimary<true>();

  const float gate = params.gates[bid];
  const auto r_ptr = params.residual + static_cast<int64_t>(bid) * 2048;
  const auto y_ptr = params.block + static_cast<int64_t>(row) * 2048;
  const auto c_out_ptr = params.combined + static_cast<int64_t>(bid) * 2048;

  Storage comb[kNumLoads];
  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
    const auto r_vec = gmem.load(r_ptr, j);
    const auto y_vec = gmem.load(y_ptr, j);
#pragma unroll
    for (uint32_t i = 0; i < kVecPairs; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
      const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
      comb[j][i] = cast<BFloat16x2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
      if constexpr (kWithNorm) {
        const auto [cx, cy] = cast<fp32x2_t>(comb[j][i]);
        sum_sq += cx * cx + cy * cy;
      }
    }
    gmem.store(c_out_ptr, comb[j], j);
  }

  if constexpr (kWithNorm) {
    const auto w_ptr = params.weight + static_cast<int64_t>(branch) * 2048;
    Storage w_vec[kNumLoads];
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
      w_vec[j] = gmem.load(w_ptr, j);
    }

    __shared__ float warp_sums[kWarpThreads];
    sum_sq = warp::reduce_sum(sum_sq);
    const uint32_t warp_id = tid / kWarpThreads;
    warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
      const float local_sum = tid < kWarps ? warp_sums[tid] : 0.0f;
      const float total_sq = warp::reduce_sum(local_sum);
      warp_sums[tid] = math::rsqrt(total_sq / 2048.0f + params.eps);
    }
    __syncthreads();
    const float inv_rms = warp_sums[warp_id];

    const auto n_out_ptr = params.normalized + static_cast<int64_t>(bid) * 2048;
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
      Storage norm_vec;
#pragma unroll
      for (uint32_t i = 0; i < kVecPairs; ++i) {
        const auto [cx, cy] = cast<fp32x2_t>(comb[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[j][i]);
        norm_vec[i] = cast<BFloat16x2>(
            fp32x2_t{cx * inv_rms * (1.0f + wx), cy * inv_rms * (1.0f + wy)});
      }
      gmem.store(n_out_ptr, norm_vec, j);
    }
  }

  PDLTriggerSecondary<true>();
}

struct HcCombineGate2048 {
  static void apply(
      tvm::ffi::TensorView block,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView gates,
      tvm::ffi::TensorView combined) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 2048}).with_dtype<bf16_t>().with_device(dev).verify(block);
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(combined);
    TensorMatcher({m, 4}).with_dtype<fp32_t>().with_device(dev).verify(gates);
    const HcCombineGate2048Params p{
        static_cast<const bf16_t*>(block.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(gates.data_ptr()),
        nullptr,
        static_cast<bf16_t*>(combined.data_ptr()),
        nullptr,
        0.0f};
    LaunchKernel(m.unwrap() * 4, 128, dev.unwrap()).enable_pdl(true)(hc_combine_gate_2048_kernel<false>, p);
  }

  static void apply_norm(
      tvm::ffi::TensorView block,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView gates,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView combined,
      tvm::ffi::TensorView normalized,
      float eps) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 2048}).with_dtype<bf16_t>().with_device(dev).verify(block);
    TensorMatcher({m, 8192})
        .with_dtype<bf16_t>()
        .with_device(dev)
        .verify(residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({8192}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({m, 4}).with_dtype<fp32_t>().with_device(dev).verify(gates);
    const HcCombineGate2048Params p{
        static_cast<const bf16_t*>(block.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(gates.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<bf16_t*>(combined.data_ptr()),
        static_cast<bf16_t*>(normalized.data_ptr()),
        eps};
    LaunchKernel(m.unwrap() * 4, 128, dev.unwrap()).enable_pdl(true)(hc_combine_gate_2048_kernel<true>, p);
  }
};

struct HcCombineGate2048FromMoeParams {
  const bf16_t* routed_per_topk;  // [M, 8, 2048]
  const bf16_t* shared_output;    // [M, 2048]
  const bf16_t* hidden_states;    // [M, 2048]
  const bf16_t* shared_gate_w;    // [2048]
  const bf16_t* residual;         // [M, 8192]
  const float* gates;             // [M, 4]
  const bf16_t* weight;           // [8192] or nullptr
  bf16_t* combined;               // [M, 8192]
  bf16_t* normalized;             // [M, 8192] or nullptr
  float routed_scale;
  float eps;
};

template <bool kWithNorm>
__global__ __launch_bounds__(128) void hc_combine_gate_2048_from_moe_kernel(
    const HcCombineGate2048FromMoeParams __grid_constant__ params) {
  using namespace device;
  using BFloat16x2 = packed_t<bf16_t>;
#if SGL_ARCH_BLACKWELL_OR_GREATER
  using Storage = AlignedVector<BFloat16x2, 8>;  // 16 bf16 = 32B per thread
  constexpr uint32_t kNumLoads = 1;
#else
  using Storage = AlignedVector<BFloat16x2, 4>;  // 8 bf16 = 16B per thread
  constexpr uint32_t kNumLoads = 2;
#endif
  constexpr uint32_t kVecPairs = kNumLoads == 1 ? 8 : 4;
  constexpr uint32_t kThreads = 128;
  constexpr uint32_t kWarps = 4;

  const uint32_t bid = blockIdx.x;
  const uint32_t row = bid >> 2;
  const uint32_t branch = bid & 3;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;
  const auto gmem = tile::Memory<Storage>::cta(kThreads);

  PDLWaitPrimary<true>();

  // 1. Compute shared_gate = sigmoid(dot(hidden_states[row], shared_gate_w))
  const auto h_ptr = params.hidden_states + static_cast<int64_t>(row) * 2048;
  const auto sw_ptr = params.shared_gate_w;
  float dot = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
    const auto hv = gmem.load(h_ptr, j);
    const auto swv = gmem.load(sw_ptr, j);
#pragma unroll
    for (uint32_t i = 0; i < kVecPairs; ++i) {
      const auto [hx, hy] = cast<fp32x2_t>(hv[i]);
      const auto [wx, wy] = cast<fp32x2_t>(swv[i]);
      dot += hx * wx + hy * wy;
    }
  }
  __shared__ float warp_sums[kWarpThreads];
  dot = warp::reduce_sum(dot);
  warp_sums[warp_id] = dot;
  __syncthreads();
  if (warp_id == 0) {
    const float local_sum = tid < kWarps ? warp_sums[tid] : 0.0f;
    const float total_dot = warp::reduce_sum(local_sum);
    warp_sums[tid] = 1.0f / (1.0f + math::exp(-total_dot));
  }
  __syncthreads();
  const float shared_gate = warp_sums[warp_id];

  // 2. Sum 8 routed experts + shared_gate * shared_output, then combine with residual.
  const float hc_gate = params.gates[bid];
  const float rscale = params.routed_scale;
  const auto r_ptr = params.residual + static_cast<int64_t>(bid) * 2048;
  const auto s_ptr = params.shared_output + static_cast<int64_t>(row) * 2048;
  const auto routed_base = params.routed_per_topk + static_cast<int64_t>(row) * (8 * 2048);
  const auto c_out_ptr = params.combined + static_cast<int64_t>(bid) * 2048;

  Storage comb[kNumLoads];
  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
    float acc_x[kVecPairs];
    float acc_y[kVecPairs];
#pragma unroll
    for (uint32_t i = 0; i < kVecPairs; ++i) {
      acc_x[i] = 0.0f;
      acc_y[i] = 0.0f;
    }
#pragma unroll
    for (uint32_t k = 0; k < 8; ++k) {
      const auto rv = gmem.load(routed_base + static_cast<int64_t>(k) * 2048, j);
#pragma unroll
      for (uint32_t i = 0; i < kVecPairs; ++i) {
        const auto [vx, vy] = cast<fp32x2_t>(rv[i]);
        acc_x[i] += vx;
        acc_y[i] += vy;
      }
    }
    const auto sv = gmem.load(s_ptr, j);
    const auto res_v = gmem.load(r_ptr, j);
#pragma unroll
    for (uint32_t i = 0; i < kVecPairs; ++i) {
      const auto [sx, sy] = cast<fp32x2_t>(sv[i]);
      const auto [rx, ry] = cast<fp32x2_t>(res_v[i]);
      // Match unfused bf16(routed_sum) + shared_gate * shared_out -> bf16 -> hc_combine
      const auto y_bf16 = cast<BFloat16x2>(fp32x2_t{
          acc_x[i] * rscale + shared_gate * sx,
          acc_y[i] * rscale + shared_gate * sy});
      const auto [yx, yy] = cast<fp32x2_t>(y_bf16);
      comb[j][i] = cast<BFloat16x2>(fp32x2_t{rx + hc_gate * yx, ry + hc_gate * yy});
      if constexpr (kWithNorm) {
        const auto [cx, cy] = cast<fp32x2_t>(comb[j][i]);
        sum_sq += cx * cx + cy * cy;
      }
    }
    gmem.store(c_out_ptr, comb[j], j);
  }

  if constexpr (kWithNorm) {
    const auto w_ptr = params.weight + static_cast<int64_t>(branch) * 2048;
    Storage w_vec[kNumLoads];
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
      w_vec[j] = gmem.load(w_ptr, j);
    }
    __syncthreads();
    sum_sq = warp::reduce_sum(sum_sq);
    warp_sums[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
      const float local_sum = tid < kWarps ? warp_sums[tid] : 0.0f;
      const float total_sq = warp::reduce_sum(local_sum);
      warp_sums[tid] = math::rsqrt(total_sq / 2048.0f + params.eps);
    }
    __syncthreads();
    const float inv_rms = warp_sums[warp_id];

    const auto n_out_ptr = params.normalized + static_cast<int64_t>(bid) * 2048;
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
      Storage norm_vec;
#pragma unroll
      for (uint32_t i = 0; i < kVecPairs; ++i) {
        const auto [cx, cy] = cast<fp32x2_t>(comb[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[j][i]);
        norm_vec[i] = cast<BFloat16x2>(
            fp32x2_t{cx * inv_rms * (1.0f + wx), cy * inv_rms * (1.0f + wy)});
      }
      gmem.store(n_out_ptr, norm_vec, j);
    }
  }

  PDLTriggerSecondary<true>();
}

struct HcCombineGate2048FromMoe {
  static void apply(
      tvm::ffi::TensorView routed_per_topk,
      tvm::ffi::TensorView shared_output,
      tvm::ffi::TensorView hidden_states,
      tvm::ffi::TensorView shared_gate_w,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView gates,
      tvm::ffi::TensorView combined,
      float routed_scale) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 8, 2048}).with_dtype<bf16_t>().with_device(dev).verify(routed_per_topk);
    TensorMatcher({m, 2048}).with_dtype<bf16_t>().with_device(dev).verify(shared_output).verify(hidden_states);
    TensorMatcher({2048}).with_dtype<bf16_t>().with_device(dev).verify(shared_gate_w);
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(combined);
    TensorMatcher({m, 4}).with_dtype<fp32_t>().with_device(dev).verify(gates);
    const HcCombineGate2048FromMoeParams p{
        static_cast<const bf16_t*>(routed_per_topk.data_ptr()),
        static_cast<const bf16_t*>(shared_output.data_ptr()),
        static_cast<const bf16_t*>(hidden_states.data_ptr()),
        static_cast<const bf16_t*>(shared_gate_w.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(gates.data_ptr()),
        nullptr,
        static_cast<bf16_t*>(combined.data_ptr()),
        nullptr,
        routed_scale,
        0.0f};
    LaunchKernel(m.unwrap() * 4, 128, dev.unwrap()).enable_pdl(true)(hc_combine_gate_2048_from_moe_kernel<false>, p);
  }

  static void apply_norm(
      tvm::ffi::TensorView routed_per_topk,
      tvm::ffi::TensorView shared_output,
      tvm::ffi::TensorView hidden_states,
      tvm::ffi::TensorView shared_gate_w,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView gates,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView combined,
      tvm::ffi::TensorView normalized,
      float routed_scale,
      float eps) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, 8, 2048}).with_dtype<bf16_t>().with_device(dev).verify(routed_per_topk);
    TensorMatcher({m, 2048}).with_dtype<bf16_t>().with_device(dev).verify(shared_output).verify(hidden_states);
    TensorMatcher({2048}).with_dtype<bf16_t>().with_device(dev).verify(shared_gate_w);
    TensorMatcher({m, 8192})
        .with_dtype<bf16_t>()
        .with_device(dev)
        .verify(residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({8192}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({m, 4}).with_dtype<fp32_t>().with_device(dev).verify(gates);
    const HcCombineGate2048FromMoeParams p{
        static_cast<const bf16_t*>(routed_per_topk.data_ptr()),
        static_cast<const bf16_t*>(shared_output.data_ptr()),
        static_cast<const bf16_t*>(hidden_states.data_ptr()),
        static_cast<const bf16_t*>(shared_gate_w.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(gates.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<bf16_t*>(combined.data_ptr()),
        static_cast<bf16_t*>(normalized.data_ptr()),
        routed_scale,
        eps};
    LaunchKernel(m.unwrap() * 4, 128, dev.unwrap()).enable_pdl(true)(hc_combine_gate_2048_from_moe_kernel<true>, p);
  }
};

}  // namespace sglang
