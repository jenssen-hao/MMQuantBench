#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

template <int WarpsPerBlock>
__global__ void affine_w8a8_m1_dp4a_kernel(
    int8_t const* __restrict__ input,
    __nv_bfloat16 const* __restrict__ activation_scale,
    int32_t const* __restrict__ input_row_sum,
    int8_t const* __restrict__ weight,
    __nv_bfloat16 const* __restrict__ weight_scale,
    int32_t const* __restrict__ weight_column_sum,
    __nv_bfloat16* __restrict__ output,
    int n,
    int k) {
  extern __shared__ int32_t shared_input[];
  int const k4 = k / 4;
  int32_t const* input4 = reinterpret_cast<int32_t const*>(input);
  int32_t const* weight4 = reinterpret_cast<int32_t const*>(weight);

  for (int index = threadIdx.x; index < k4; index += blockDim.x) {
    shared_input[index] = input4[index];
  }
  __syncthreads();

  int const lane = threadIdx.x & 31;
  int const warp = threadIdx.x >> 5;
  int output_index = blockIdx.x * WarpsPerBlock + warp;
  int const output_stride = gridDim.x * WarpsPerBlock;
  float const scale_a = __bfloat162float(activation_scale[0]);
  int32_t const correction_a = input_row_sum[0] + k;

  for (; output_index < n; output_index += output_stride) {
    int32_t accumulator = 0;
    int32_t const* weight_row = weight4 + output_index * k4;
    for (int index = lane; index < k4; index += 32) {
      accumulator = __dp4a(shared_input[index], weight_row[index], accumulator);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      accumulator += __shfl_down_sync(0xffffffffu, accumulator, offset);
    }
    if (lane == 0) {
      int32_t const corrected =
          accumulator + correction_a + weight_column_sum[output_index];
      float const scale_b = __bfloat162float(weight_scale[output_index]);
      float const combined_scale = scale_a * scale_b;
      output[output_index] = __float2bfloat16_rn(
          static_cast<float>(corrected) * combined_scale);
    }
  }
}

void check_cuda(cudaError_t result, char const* operation) {
  TORCH_CHECK(
      result == cudaSuccess, operation, " failed: ", cudaGetErrorString(result));
}

torch::Tensor affine_w8a8_m1_dp4a(
    torch::Tensor input,
    torch::Tensor activation_scale,
    torch::Tensor input_row_sum,
    torch::Tensor weight,
    torch::Tensor weight_scale,
    torch::Tensor weight_column_sum,
    int64_t warps_per_block) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "input and weight must be CUDA tensors");
  TORCH_CHECK(input.device() == weight.device(), "input and weight must be on one device");
  TORCH_CHECK(
      input.scalar_type() == torch::kInt8 && weight.scalar_type() == torch::kInt8,
      "input and weight must be INT8");
  TORCH_CHECK(
      activation_scale.scalar_type() == torch::kBFloat16 &&
          weight_scale.scalar_type() == torch::kBFloat16,
      "activation and weight scales must be BF16");
  TORCH_CHECK(
      input_row_sum.scalar_type() == torch::kInt32 &&
          weight_column_sum.scalar_type() == torch::kInt32,
      "row and column sums must be INT32");
  TORCH_CHECK(
      input.is_contiguous() && activation_scale.is_contiguous() &&
          input_row_sum.is_contiguous() && weight.is_contiguous() &&
          weight_scale.is_contiguous() && weight_column_sum.is_contiguous(),
      "all inputs must be contiguous");
  TORCH_CHECK(
      input.dim() == 2 && input.size(0) == 1 && weight.dim() == 2,
      "input must be [1,K] and weight must be [N,K]");

  int64_t const n64 = weight.size(0);
  int64_t const k64 = input.size(1);
  TORCH_CHECK(weight.size(1) == k64, "weight K must match input K");
  TORCH_CHECK(k64 > 0 && k64 % 32 == 0, "K must be positive and divisible by 32");
  TORCH_CHECK(n64 > 0 && n64 <= INT32_MAX && k64 <= INT32_MAX, "N or K is too large");
  TORCH_CHECK(
      activation_scale.numel() == 1 && input_row_sum.numel() == 1 &&
          weight_scale.numel() == n64 && weight_column_sum.numel() == n64,
      "invalid affine scale or sum shape");
  TORCH_CHECK(
      activation_scale.device() == input.device() &&
          input_row_sum.device() == input.device() &&
          weight_scale.device() == input.device() &&
          weight_column_sum.device() == input.device(),
      "all inputs must be on one device");
  TORCH_CHECK(
      warps_per_block == 4 || warps_per_block == 8 || warps_per_block == 16,
      "warps_per_block must be 4, 8, or 16");

  c10::cuda::CUDAGuard device_guard(input.device());
  auto output = torch::empty({1, n64}, input.options().dtype(torch::kBFloat16));
  int const n = static_cast<int>(n64);
  int const k = static_cast<int>(k64);
  int const sm_count = at::cuda::getDeviceProperties(input.get_device())->multiProcessorCount;
  int const desired_blocks = sm_count * 4;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  size_t const shared_bytes = static_cast<size_t>(k);

  if (warps_per_block == 4) {
    int const blocks = std::min((n + 3) / 4, desired_blocks);
    affine_w8a8_m1_dp4a_kernel<4><<<blocks, 128, shared_bytes, stream>>>(
        input.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(activation_scale.data_ptr()),
        input_row_sum.data_ptr<int32_t>(),
        weight.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(weight_scale.data_ptr()),
        weight_column_sum.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        n,
        k);
  } else if (warps_per_block == 8) {
    int const blocks = std::min((n + 7) / 8, desired_blocks);
    affine_w8a8_m1_dp4a_kernel<8><<<blocks, 256, shared_bytes, stream>>>(
        input.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(activation_scale.data_ptr()),
        input_row_sum.data_ptr<int32_t>(),
        weight.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(weight_scale.data_ptr()),
        weight_column_sum.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        n,
        k);
  } else {
    int const blocks = std::min((n + 15) / 16, desired_blocks);
    affine_w8a8_m1_dp4a_kernel<16><<<blocks, 512, shared_bytes, stream>>>(
        input.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(activation_scale.data_ptr()),
        input_row_sum.data_ptr<int32_t>(),
        weight.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(weight_scale.data_ptr()),
        weight_column_sum.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        n,
        k);
  }
  check_cuda(cudaGetLastError(), "affine W8A8 M=1 DP4A launch");
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "affine_w8a8_m1_dp4a",
      &affine_w8a8_m1_dp4a,
      "Affine W8A8 M=1 DP4A GEMV");
}
