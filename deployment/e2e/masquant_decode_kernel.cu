#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace {
__device__ __forceinline__ float div_full(float a, float b) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

template<bool RoundDivide>
__device__ __forceinline__ float transformed(__nv_bfloat16 x, __nv_bfloat16 s) {
  float a = __bfloat162float(x), b = __bfloat162float(s);
  float value = RoundDivide ? __fdiv_rn(a, b) : div_full(a, b);
  return __bfloat162float(__float2bfloat16_rn(value));
}

template<int Warps, bool RoundDivide>
__global__ void smooth_quant_dp4a(
    __nv_bfloat16 const* input, __nv_bfloat16 const* smooth,
    int8_t const* weight, __nv_bfloat16 const* weight_scale,
    int32_t const* column_sum, __nv_bfloat16 const* bias,
    __nv_bfloat16* output, int n, int k, int8_t* debug_codes,
    __nv_bfloat16* debug_scale, int32_t* debug_sum) {
  extern __shared__ int packed[];
  __shared__ float reductions[Warps];
  __shared__ float activation_scale;
  __shared__ int row_sum;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float maximum = 0.f;
  for (int i = threadIdx.x; i < k; i += blockDim.x)
    maximum = fmaxf(maximum, fabsf(transformed<RoundDivide>(input[i], smooth[i])));
  for (int d = 16; d; d >>= 1)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, d));
  if (lane == 0) reductions[warp] = maximum;
  __syncthreads();
  if (warp == 0) {
    maximum = lane < Warps ? reductions[lane] : 0.f;
    for (int d = 16; d; d >>= 1)
      maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, d));
    if (lane == 0) activation_scale = fmaxf(div_full(maximum, 127.f), 1.e-8f);
  }
  __syncthreads();
  float scale = activation_scale;
  int partial = 0;
  for (int i = threadIdx.x; i < k / 4; i += blockDim.x) {
    unsigned int word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int index = i * 4 + j;
      float value = transformed<RoundDivide>(input[index], smooth[index]);
      float normalized = fmaxf(-127.f, fminf(127.f, div_full(value, scale)));
      int code = max(-127, min(127, __float2int_rn(normalized))) - 1;
      partial += code;
      word |= static_cast<unsigned int>(static_cast<uint8_t>(code)) << (j * 8);
    }
    packed[i] = static_cast<int>(word);
    if (debug_codes && blockIdx.x == 0) reinterpret_cast<int*>(debug_codes)[i] = word;
  }
  for (int d = 16; d; d >>= 1) partial += __shfl_down_sync(0xffffffff, partial, d);
  if (lane == 0) reductions[warp] = static_cast<float>(partial);
  __syncthreads();
  if (warp == 0) {
    partial = lane < Warps ? static_cast<int>(reductions[lane]) : 0;
    for (int d = 16; d; d >>= 1) partial += __shfl_down_sync(0xffffffff, partial, d);
    if (lane == 0) {
      row_sum = partial;
      if (debug_codes && blockIdx.x == 0) {
        debug_sum[0] = partial;
        debug_scale[0] = __float2bfloat16_rn(scale);
      }
    }
  }
  __syncthreads();
  auto weights = reinterpret_cast<int const*>(weight);
  int k4 = k / 4;
  float sa = __bfloat162float(__float2bfloat16_rn(scale));
  for (int out = blockIdx.x * Warps + warp; out < n; out += gridDim.x * Warps) {
    int acc = 0;
    for (int i = lane; i < k4; i += 32) acc = __dp4a(packed[i], weights[out * k4 + i], acc);
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
    if (lane == 0) {
      int corrected = acc + row_sum + column_sum[out] + k;
      float combined = sa * __bfloat162float(weight_scale[out]);
      auto result = __float2bfloat16_rn(static_cast<float>(corrected) * combined);
      if (bias) result = __float2bfloat16_rn(__bfloat162float(result) + __bfloat162float(bias[out]));
      output[out] = result;
    }
  }
}

void gemv(torch::Tensor input, torch::Tensor smooth, torch::Tensor weight,
          torch::Tensor scale, torch::Tensor sums, c10::optional<torch::Tensor> bias,
          torch::Tensor output, bool round_divide,
          c10::optional<torch::Tensor> debug_codes, c10::optional<torch::Tensor> debug_scale,
          c10::optional<torch::Tensor> debug_sum) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kBFloat16 &&
    input.is_contiguous() && input.dim() == 2 && input.size(0) == 1, "expected CUDA BF16 [1,K]");
  int k = input.size(1), n = weight.size(0);
  TORCH_CHECK(k > 0 && k <= 16384 && k % 32 == 0 && n > 0, "unsupported GEMV shape");
  for (auto const& t : {smooth, weight, scale, sums, output})
    TORCH_CHECK(t.device() == input.device() && t.is_contiguous(), "device/layout mismatch");
  TORCH_CHECK(smooth.scalar_type() == torch::kBFloat16 && smooth.numel() == k &&
    weight.scalar_type() == torch::kInt8 && weight.dim() == 2 && weight.size(1) == k &&
    scale.scalar_type() == torch::kBFloat16 && scale.numel() == n &&
    sums.scalar_type() == torch::kInt32 && sums.numel() == n &&
    output.scalar_type() == torch::kBFloat16 && output.dim() == 2 &&
    output.size(0) == 1 && output.size(1) == n, "invalid GEMV buffers");
  if (bias) TORCH_CHECK(bias->device() == input.device() && bias->is_contiguous() &&
    bias->scalar_type() == torch::kBFloat16 && bias->numel() == n, "invalid bias");
  if (debug_codes) TORCH_CHECK(debug_scale && debug_sum &&
    debug_codes->device() == input.device() && debug_codes->is_contiguous() &&
    debug_codes->scalar_type() == torch::kInt8 && debug_codes->numel() == k &&
    debug_scale->device() == input.device() && debug_scale->is_contiguous() &&
    debug_scale->scalar_type() == torch::kBFloat16 && debug_scale->numel() == 1 &&
    debug_sum->device() == input.device() && debug_sum->is_contiguous() &&
    debug_sum->scalar_type() == torch::kInt32 && debug_sum->numel() == 1, "invalid debug buffers");
  c10::cuda::CUDAGuard guard(input.device());
  auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  auto x = reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr());
  auto s = reinterpret_cast<__nv_bfloat16 const*>(smooth.data_ptr());
  auto w = weight.data_ptr<int8_t>();
  auto sw = reinterpret_cast<__nv_bfloat16 const*>(scale.data_ptr());
  auto cs = sums.data_ptr<int32_t>();
  auto b = bias ? reinterpret_cast<__nv_bfloat16 const*>(bias->data_ptr()) : nullptr;
  auto out = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
  auto dq = debug_codes ? debug_codes->data_ptr<int8_t>() : nullptr;
  auto ds = debug_scale ? reinterpret_cast<__nv_bfloat16*>(debug_scale->data_ptr()) : nullptr;
  auto dr = debug_sum ? debug_sum->data_ptr<int32_t>() : nullptr;
  int warps = n <= 1024 ? 8 : 16;
  int blocks = std::min((n + warps - 1) / warps,
    at::cuda::getDeviceProperties(input.get_device())->multiProcessorCount * 4);
  if (warps == 8) {
    if (round_divide) smooth_quant_dp4a<8,true><<<blocks,256,k,stream>>>(x,s,w,sw,cs,b,out,n,k,dq,ds,dr);
    else smooth_quant_dp4a<8,false><<<blocks,256,k,stream>>>(x,s,w,sw,cs,b,out,n,k,dq,ds,dr);
  } else {
    if (round_divide) smooth_quant_dp4a<16,true><<<blocks,512,k,stream>>>(x,s,w,sw,cs,b,out,n,k,dq,ds,dr);
    else smooth_quant_dp4a<16,false><<<blocks,512,k,stream>>>(x,s,w,sw,cs,b,out,n,k,dq,ds,dr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv", &gemv, "BF16 smooth + corrected A8 + affine DP4A + BF16/bias");
}
