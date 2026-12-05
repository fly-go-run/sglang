// Fast Blackwell (SM120) W8A16 group-128 (INT8 or FP8-E4M3) -> BF16 dequantization
// kernels for prefill (M > 64), ensuring 100% identical dequantized weights between
// prefill (L1) and decode/verify (Triton TC W8A16 GEMV).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace sglang::dense_fp8::sm120 {

namespace ptx {
__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw2) {
  __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
}  // namespace ptx

__global__ void fp8_dequant_g128_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int64_t total_vec16,
    int32_t num_groups_per_row,
    int32_t vec16_per_row) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec16) return;
  const int64_t row = idx / vec16_per_row;
  const int32_t vcol = static_cast<int32_t>(idx - row * vec16_per_row);
  const int32_t g = vcol >> 3;  // 128 / 16 = 8 vec16 per group
  const float s = w_scale[row * num_groups_per_row + g];
  const uint4 w16 = ptx::ld_cs_u4(w_fp8 + (idx << 4));

  auto cvt_store = [&](uint32_t u32, __nv_bfloat162* dst) {
    const float2 f0 = ptx::fp8x2_to_f32x2(static_cast<uint16_t>(u32 & 0xFFFFu));
    const float2 f1 = ptx::fp8x2_to_f32x2(static_cast<uint16_t>(u32 >> 16));
    dst[0] = __float22bfloat162_rn(make_float2(f0.x * s, f0.y * s));
    dst[1] = __float22bfloat162_rn(make_float2(f1.x * s, f1.y * s));
  };

  __nv_bfloat162 out8[8];
  cvt_store(w16.x, out8 + 0);
  cvt_store(w16.y, out8 + 2);
  cvt_store(w16.z, out8 + 4);
  cvt_store(w16.w, out8 + 6);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4)) = *reinterpret_cast<const uint4*>(out8 + 0);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4) + 8) = *reinterpret_cast<const uint4*>(out8 + 4);
}

__global__ void int8_dequant_g128_bf16_kernel(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int64_t total_vec16,
    int32_t num_groups_per_row,
    int32_t vec16_per_row) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec16) return;
  const int64_t row = idx / vec16_per_row;
  const int32_t vcol = static_cast<int32_t>(idx - row * vec16_per_row);
  const int32_t g = vcol >> 3;
  const float s = w_scale[row * num_groups_per_row + g];
  const uint4 w16 = ptx::ld_cs_u4(w_i8 + (idx << 4));

  auto cvt_store = [&](uint32_t u32, __nv_bfloat162* dst) {
    const int8_t b0 = static_cast<int8_t>(u32 & 0xFFu);
    const int8_t b1 = static_cast<int8_t>((u32 >> 8) & 0xFFu);
    const int8_t b2 = static_cast<int8_t>((u32 >> 16) & 0xFFu);
    const int8_t b3 = static_cast<int8_t>((u32 >> 24) & 0xFFu);
    dst[0] = __float22bfloat162_rn(make_float2(static_cast<float>(b0) * s, static_cast<float>(b1) * s));
    dst[1] = __float22bfloat162_rn(make_float2(static_cast<float>(b2) * s, static_cast<float>(b3) * s));
  };

  __nv_bfloat162 out8[8];
  cvt_store(w16.x, out8 + 0);
  cvt_store(w16.y, out8 + 2);
  cvt_store(w16.z, out8 + 4);
  cvt_store(w16.w, out8 + 6);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4)) = *reinterpret_cast<const uint4*>(out8 + 0);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4) + 8) = *reinterpret_cast<const uint4*>(out8 + 4);
}

__global__ void int8_dequant_g32_bf16_kernel(
    const int8_t* __restrict__ w_i8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int64_t total_vec16,
    int32_t num_groups_per_row,
    int32_t vec16_per_row) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec16) return;
  const int64_t row = idx / vec16_per_row;
  const int32_t vcol = static_cast<int32_t>(idx - row * vec16_per_row);
  const int32_t g = vcol >> 1;  // 32 / 16 = 2 vec16 per group
  const float s = __bfloat162float(w_scale[row * num_groups_per_row + g]);
  const uint4 w16 = ptx::ld_cs_u4(w_i8 + (idx << 4));

  auto cvt_store = [&](uint32_t u32, __nv_bfloat162* dst) {
    const int8_t b0 = static_cast<int8_t>(u32 & 0xFFu);
    const int8_t b1 = static_cast<int8_t>((u32 >> 8) & 0xFFu);
    const int8_t b2 = static_cast<int8_t>((u32 >> 16) & 0xFFu);
    const int8_t b3 = static_cast<int8_t>((u32 >> 24) & 0xFFu);
    dst[0] = __float22bfloat162_rn(make_float2(static_cast<float>(b0) * s, static_cast<float>(b1) * s));
    dst[1] = __float22bfloat162_rn(make_float2(static_cast<float>(b2) * s, static_cast<float>(b3) * s));
  };

  __nv_bfloat162 out8[8];
  cvt_store(w16.x, out8 + 0);
  cvt_store(w16.y, out8 + 2);
  cvt_store(w16.z, out8 + 4);
  cvt_store(w16.w, out8 + 6);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4)) = *reinterpret_cast<const uint4*>(out8 + 0);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4) + 8) = *reinterpret_cast<const uint4*>(out8 + 4);
}

__global__ void uint8_dequant_g16_bf16_kernel(
    const uint8_t* __restrict__ w_u8,
    const __nv_bfloat16* __restrict__ w_sT,
    const __nv_bfloat16* __restrict__ w_zT,
    __nv_bfloat16* __restrict__ w_bf16,
    int64_t total_vec16,
    int32_t N,
    int32_t vec16_per_row) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec16) return;
  const int64_t row = idx / vec16_per_row;
  const int32_t g = static_cast<int32_t>(idx - row * vec16_per_row);  // 16 elems = 1 vec16 = 1 group!
  const int64_t sg_off = static_cast<int64_t>(g) * N + row;
  const float s = __bfloat162float(w_sT[sg_off]);
  const float z = __bfloat162float(w_zT[sg_off]);
  const uint4 w16 = ptx::ld_cs_u4(w_u8 + (idx << 4));

  auto cvt_store = [&](uint32_t u32, __nv_bfloat162* dst) {
    const uint8_t b0 = static_cast<uint8_t>(u32 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((u32 >> 8) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((u32 >> 16) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((u32 >> 24) & 0xFFu);
    dst[0] = __float22bfloat162_rn(make_float2(static_cast<float>(b0) * s + z, static_cast<float>(b1) * s + z));
    dst[1] = __float22bfloat162_rn(make_float2(static_cast<float>(b2) * s + z, static_cast<float>(b3) * s + z));
  };

  __nv_bfloat162 out8[8];
  cvt_store(w16.x, out8 + 0);
  cvt_store(w16.y, out8 + 2);
  cvt_store(w16.z, out8 + 4);
  cvt_store(w16.w, out8 + 6);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4)) = *reinterpret_cast<const uint4*>(out8 + 0);
  *reinterpret_cast<uint4*>(w_bf16 + (idx << 4) + 8) = *reinterpret_cast<const uint4*>(out8 + 4);
}

struct Sm120Fp8W8A16 {
  static void dequant_g128(
      tvm::ffi::TensorView w_fp8,
      tvm::ffi::TensorView w_scale,
      tvm::ffi::TensorView w_bf16) {
    using namespace host;
    const auto dev = w_fp8.device();
    const int32_t N = static_cast<int32_t>(w_fp8.size(0));
    const int32_t K = static_cast<int32_t>(w_fp8.size(1));
    CHECK_HOST((K % 128) == 0) << "K must be divisible by 128";
    const int32_t vec16_per_row = K >> 4;
    const int64_t total_vec16 = static_cast<int64_t>(N) * vec16_per_row;
    const int threads = 256;
    const int grid = static_cast<int>((total_vec16 + threads - 1) / threads);
    LaunchKernel(grid, threads, dev)(
        fp8_dequant_g128_bf16_kernel,
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        static_cast<const float*>(w_scale.data_ptr()),
        static_cast<__nv_bfloat16*>(w_bf16.data_ptr()),
        total_vec16,
        K >> 7,
        vec16_per_row);
  }

  static void dequant_int8_g128(
      tvm::ffi::TensorView w_i8,
      tvm::ffi::TensorView w_scale,
      tvm::ffi::TensorView w_bf16) {
    using namespace host;
    const auto dev = w_i8.device();
    const int32_t N = static_cast<int32_t>(w_i8.size(0));
    const int32_t K = static_cast<int32_t>(w_i8.size(1));
    CHECK_HOST((K % 128) == 0) << "K must be divisible by 128";
    const int32_t vec16_per_row = K >> 4;
    const int64_t total_vec16 = static_cast<int64_t>(N) * vec16_per_row;
    const int threads = 256;
    const int grid = static_cast<int>((total_vec16 + threads - 1) / threads);
    LaunchKernel(grid, threads, dev)(
        int8_dequant_g128_bf16_kernel,
        static_cast<const int8_t*>(w_i8.data_ptr()),
        static_cast<const float*>(w_scale.data_ptr()),
        static_cast<__nv_bfloat16*>(w_bf16.data_ptr()),
        total_vec16,
        K >> 7,
        vec16_per_row);
  }

  static void dequant_int8_g32(
      tvm::ffi::TensorView w_i8,
      tvm::ffi::TensorView w_scale,
      tvm::ffi::TensorView w_bf16) {
    using namespace host;
    const auto dev = w_i8.device();
    const int32_t N = static_cast<int32_t>(w_i8.size(0));
    const int32_t K = static_cast<int32_t>(w_i8.size(1));
    CHECK_HOST((K % 32) == 0) << "K must be divisible by 32";
    const int32_t vec16_per_row = K >> 4;
    const int64_t total_vec16 = static_cast<int64_t>(N) * vec16_per_row;
    const int threads = 256;
    const int grid = static_cast<int>((total_vec16 + threads - 1) / threads);
    LaunchKernel(grid, threads, dev)(
        int8_dequant_g32_bf16_kernel,
        static_cast<const int8_t*>(w_i8.data_ptr()),
        static_cast<const __nv_bfloat16*>(w_scale.data_ptr()),
        static_cast<__nv_bfloat16*>(w_bf16.data_ptr()),
        total_vec16,
        K >> 5,
        vec16_per_row);
  }

  static void dequant_uint8_g16(
      tvm::ffi::TensorView w_u8,
      tvm::ffi::TensorView w_sT,
      tvm::ffi::TensorView w_zT,
      tvm::ffi::TensorView w_bf16) {
    using namespace host;
    const auto dev = w_u8.device();
    const int32_t N = static_cast<int32_t>(w_u8.size(0));
    const int32_t K = static_cast<int32_t>(w_u8.size(1));
    CHECK_HOST((K % 16) == 0) << "K must be divisible by 16";
    const int32_t vec16_per_row = K >> 4;
    const int64_t total_vec16 = static_cast<int64_t>(N) * vec16_per_row;
    const int threads = 256;
    const int grid = static_cast<int>((total_vec16 + threads - 1) / threads);
    LaunchKernel(grid, threads, dev)(
        uint8_dequant_g16_bf16_kernel,
        static_cast<const uint8_t*>(w_u8.data_ptr()),
        static_cast<const __nv_bfloat16*>(w_sT.data_ptr()),
        static_cast<const __nv_bfloat16*>(w_zT.data_ptr()),
        static_cast<__nv_bfloat16*>(w_bf16.data_ptr()),
        total_vec16,
        N,
        vec16_per_row);
  }
};

}  // namespace sglang::dense_fp8::sm120
