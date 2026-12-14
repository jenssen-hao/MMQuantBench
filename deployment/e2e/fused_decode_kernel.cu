#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace {
// Triton uses PTX div.full.f32. Keep it explicit: approximate reciprocal and
// multiplication can change nearest-even codes at half-integer boundaries.
__device__ __forceinline__ float div_full(float a, float b) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

template <int Warps, bool Static>
__global__ void fused_quant_dp4a(
    __nv_bfloat16 const* __restrict__ input,
    __nv_bfloat16 const* __restrict__ static_scale,
    int8_t const* __restrict__ weight,
    __nv_bfloat16 const* __restrict__ weight_scale,
    int32_t const* __restrict__ column_sum,
    __nv_bfloat16 const* __restrict__ bias,
    __nv_bfloat16* __restrict__ output,
    int n, int k, int8_t* debug_codes, __nv_bfloat16* debug_scale, int32_t* debug_sum) {
  extern __shared__ int packed[];
  __shared__ float reductions[Warps];
  __shared__ float quant_scale;
  __shared__ int row_sum;
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  float maximum = 0.0f;
  if (!Static) {
    for (int i = threadIdx.x; i < k; i += blockDim.x)
      maximum = fmaxf(maximum, fabsf(__bfloat162float(input[i])));
    for (int offset = 16; offset; offset >>= 1)
      maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    if (lane == 0) reductions[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
      maximum = lane < Warps ? reductions[lane] : 0.0f;
      for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
      if (lane == 0) quant_scale = fmaxf(div_full(maximum, 127.0f), 1.0e-8f);
    }
  } else if (threadIdx.x == 0) {
    quant_scale = __bfloat162float(static_scale[0]);
  }
  __syncthreads();
  float scale = quant_scale;
  int partial = 0;
  for (int i = threadIdx.x; i < k / 4; i += blockDim.x) {
    unsigned int word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float normalized = fmaxf(-127.0f, fminf(127.0f, div_full(__bfloat162float(input[4*i+j]), scale)));
      int code = __float2int_rn(normalized);
      code = max(-127, min(127, code)) - 1;
      partial += code;
      word |= static_cast<unsigned int>(static_cast<uint8_t>(code)) << (8*j);
    }
    packed[i] = static_cast<int>(word);
    if (debug_codes && blockIdx.x == 0) reinterpret_cast<int*>(debug_codes)[i] = word;
  }
  for (int offset = 16; offset; offset >>= 1)
    partial += __shfl_down_sync(0xffffffff, partial, offset);
  if (lane == 0) reductions[warp] = static_cast<float>(partial);
  __syncthreads();
  if (warp == 0) {
    partial = lane < Warps ? static_cast<int>(reductions[lane]) : 0;
    for (int offset = 16; offset; offset >>= 1)
      partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0) {
      row_sum = partial;
      if (debug_codes && blockIdx.x == 0) {
        debug_sum[0] = partial;
        debug_scale[0] = __float2bfloat16_rn(scale);
      }
    }
  }
  __syncthreads();
  float const scale_a = __bfloat162float(__float2bfloat16_rn(scale));
  int const correction = row_sum + k;
  int const k4 = k / 4;
  auto weights = reinterpret_cast<int const*>(weight);
  for (int out = blockIdx.x * Warps + warp; out < n; out += gridDim.x * Warps) {
    int accumulator = 0;
    for (int i = lane; i < k4; i += 32)
      accumulator = __dp4a(packed[i], weights[out*k4+i], accumulator);
    for (int offset = 16; offset; offset >>= 1)
      accumulator += __shfl_down_sync(0xffffffff, accumulator, offset);
    if (lane == 0) {
      int corrected = accumulator + correction + column_sum[out];
      float combined = scale_a * __bfloat162float(weight_scale[out]);
      auto result = __float2bfloat16_rn(static_cast<float>(corrected) * combined);
      // The original backend rounds GEMM output to BF16 before its bias add.
      if (bias) result = __float2bfloat16_rn(__bfloat162float(result) + __bfloat162float(bias[out]));
      output[out] = result;
    }
  }
}

void fused_gemv(torch::Tensor input, torch::Tensor weight, torch::Tensor weight_scale,
                torch::Tensor column_sum, c10::optional<torch::Tensor> bias,
                c10::optional<torch::Tensor> static_scale, torch::Tensor output,
                c10::optional<torch::Tensor> debug_codes,
                c10::optional<torch::Tensor> debug_scale,
                c10::optional<torch::Tensor> debug_sum) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kBFloat16 && input.is_contiguous(),
              "input must be contiguous CUDA BF16");
  TORCH_CHECK(input.dim() == 2 && input.size(0) == 1, "expected [1,K]");
  int64_t k = input.size(1), n = weight.size(0);
  TORCH_CHECK(k > 0 && k % 32 == 0 && k <= 16384 && n > 0 && n <= INT32_MAX,
              "unsupported M=1 shape");
  TORCH_CHECK(weight.dim() == 2 && weight.size(1) == k && weight.scalar_type() == torch::kInt8,
              "weight must be INT8 [N,K]");
  TORCH_CHECK(weight_scale.numel() == n && weight_scale.scalar_type() == torch::kBFloat16 &&
              column_sum.numel() == n && column_sum.scalar_type() == torch::kInt32,
              "invalid affine scales/sums");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == 1 && output.size(1) == n &&
              output.scalar_type() == torch::kBFloat16, "invalid output");
  for (auto const& t : {weight, weight_scale, column_sum, output})
    TORCH_CHECK(t.device() == input.device() && t.is_contiguous(), "device/layout mismatch");
  if (bias) TORCH_CHECK(bias->device() == input.device() && bias->is_contiguous() &&
                        bias->scalar_type() == torch::kBFloat16 && bias->numel() == n, "invalid bias");
  if (static_scale) TORCH_CHECK(static_scale->device() == input.device() && static_scale->is_contiguous() &&
                        static_scale->scalar_type() == torch::kBFloat16 && static_scale->numel() == 1, "invalid static scale");
  if (debug_codes) {
    TORCH_CHECK(debug_scale && debug_sum && debug_codes->device() == input.device() &&
        debug_scale->device() == input.device() && debug_sum->device() == input.device() &&
        debug_codes->is_contiguous() && debug_scale->is_contiguous() && debug_sum->is_contiguous() &&
        debug_codes->numel() == k && debug_codes->scalar_type() == torch::kInt8 &&
        debug_scale->numel() == 1 && debug_scale->scalar_type() == torch::kBFloat16 &&
        debug_sum->numel() == 1 && debug_sum->scalar_type() == torch::kInt32, "invalid debug buffers");
  }
  c10::cuda::CUDAGuard guard(input.device());
  auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  int warps = n <= 1024 ? 8 : 16;
  int blocks = std::min(static_cast<int>((n + warps - 1) / warps),
      at::cuda::getDeviceProperties(input.get_device())->multiProcessorCount * 4);
  auto a = reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr());
  auto sa = static_scale ? reinterpret_cast<__nv_bfloat16 const*>(static_scale->data_ptr()) : nullptr;
  auto b = weight.data_ptr<int8_t>();
  auto sb = reinterpret_cast<__nv_bfloat16 const*>(weight_scale.data_ptr());
  auto cs = column_sum.data_ptr<int32_t>();
  auto bi = bias ? reinterpret_cast<__nv_bfloat16 const*>(bias->data_ptr()) : nullptr;
  auto out = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
  auto dq = debug_codes ? debug_codes->data_ptr<int8_t>() : nullptr;
  auto ds = debug_scale ? reinterpret_cast<__nv_bfloat16*>(debug_scale->data_ptr()) : nullptr;
  auto dr = debug_sum ? debug_sum->data_ptr<int32_t>() : nullptr;
  if (warps == 8) {
    if (static_scale) fused_quant_dp4a<8,true><<<blocks,256,k,stream>>>(a,sa,b,sb,cs,bi,out,n,k,dq,ds,dr);
    else fused_quant_dp4a<8,false><<<blocks,256,k,stream>>>(a,sa,b,sb,cs,bi,out,n,k,dq,ds,dr);
  } else {
    if (static_scale) fused_quant_dp4a<16,true><<<blocks,512,k,stream>>>(a,sa,b,sb,cs,bi,out,n,k,dq,ds,dr);
    else fused_quant_dp4a<16,false><<<blocks,512,k,stream>>>(a,sa,b,sb,cs,bi,out,n,k,dq,ds,dr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void hadamard_quant_kernel(
    __nv_bfloat16 const* input, int8_t const* matrix, __nv_bfloat16 const* scale,
    int8_t* codes, int32_t* row_sum, __nv_bfloat16* debug_value,
    int groups, int power2, float normalization) {
  extern __shared__ float values[];
  __shared__ int sums[32];
  int k = groups * power2;
  for (int i = threadIdx.x; i < k; i += blockDim.x) values[i] = __bfloat162float(input[i]);
  __syncthreads();
  for (int stride = 1; stride < power2; stride <<= 1) {
    for (int pair = threadIdx.x; pair < k/2; pair += blockDim.x) {
      int g = pair / (power2/2), local = pair % (power2/2);
      int left = g*power2 + (local / stride)*(stride*2) + local % stride;
      int right = left + stride;
      float a = values[left], b = values[right];
      values[left] = a+b;
      values[right] = a-b;
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < k; i += blockDim.x)
    values[i] = __bfloat162float(__float2bfloat16_rn(values[i]*normalization));
  __syncthreads();
  int partial = 0;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    int out_group = i/power2, p = i%power2;
    float mixed = 0.0f;
    for (int g=0; g<groups; ++g) mixed += values[g*power2+p] * static_cast<float>(matrix[out_group*groups+g]);
    auto bf16 = __float2bfloat16_rn(mixed);
    if (debug_value) debug_value[i] = bf16;
    float normalized=fmaxf(-127.0f,fminf(127.0f,div_full(__bfloat162float(bf16),__bfloat162float(scale[0]))));
    int q = __float2int_rn(normalized) - 1;
    codes[i] = q;
    partial += q;
  }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int offset=16; offset; offset>>=1) partial += __shfl_down_sync(0xffffffff,partial,offset);
  if (lane==0) sums[warp]=partial;
  __syncthreads();
  if (warp==0) {
    partial = sums[lane];
    for (int offset=16; offset; offset>>=1) partial += __shfl_down_sync(0xffffffff,partial,offset);
    if (lane==0) row_sum[0]=partial;
  }
}

__global__ void encoded_gemv_kernel(
    int8_t const* input, __nv_bfloat16 const* scale, int32_t const* row_sum,
    int8_t const* weight, __nv_bfloat16 const* weight_scale, int32_t const* column_sum,
    __nv_bfloat16 const* bias, __nv_bfloat16* output, int n, int k) {
  extern __shared__ int packed[];
  auto a = reinterpret_cast<int const*>(input);
  auto b = reinterpret_cast<int const*>(weight);
  int k4=k/4;
  for (int i=threadIdx.x; i<k4; i+=blockDim.x) packed[i]=a[i];
  __syncthreads();
  int lane=threadIdx.x&31, warp=threadIdx.x>>5;
  for (int out=blockIdx.x*16+warp; out<n; out+=gridDim.x*16) {
    int accumulator=0;
    for(int i=lane;i<k4;i+=32) accumulator=__dp4a(packed[i],b[out*k4+i],accumulator);
    for(int offset=16;offset;offset>>=1) accumulator+=__shfl_down_sync(0xffffffff,accumulator,offset);
    if(lane==0) {
      int corrected=accumulator+row_sum[0]+column_sum[out]+k;
      float combined=__bfloat162float(scale[0])*__bfloat162float(weight_scale[out]);
      auto value=__float2bfloat16_rn(static_cast<float>(corrected)*combined);
      if(bias) value=__float2bfloat16_rn(__bfloat162float(value)+__bfloat162float(bias[out]));
      output[out]=value;
    }
  }
}

void hadamard_gemv(torch::Tensor input, torch::Tensor matrix, torch::Tensor scale,
    torch::Tensor weight, torch::Tensor weight_scale, torch::Tensor column_sum,
    c10::optional<torch::Tensor> bias, torch::Tensor output, torch::Tensor codes,
    torch::Tensor row_sum, c10::optional<torch::Tensor> debug_value) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type()==torch::kBFloat16 && input.dim()==2 &&
    input.size(0)==1 && input.is_contiguous(), "expected contiguous BF16 CUDA [1,K]");
  int k=input.size(1), n=weight.size(0), groups=matrix.size(0), power2=k/groups;
  TORCH_CHECK(groups>0 && k%groups==0 && power2>0 && power2<=1024 &&
    (power2&(power2-1))==0 && k<=16384 && k%32==0, "unsupported Hadamard shape");
  for(auto const& t:{matrix,scale,weight,weight_scale,column_sum,output,codes,row_sum})
    TORCH_CHECK(t.device()==input.device() && t.is_contiguous(), "device/layout mismatch");
  TORCH_CHECK(matrix.dim()==2 && matrix.size(1)==groups && matrix.scalar_type()==torch::kInt8 &&
    scale.numel()==1 && scale.scalar_type()==torch::kBFloat16 && weight.dim()==2 &&
    weight.size(1)==k && weight.scalar_type()==torch::kInt8 && weight_scale.numel()==n &&
    weight_scale.scalar_type()==torch::kBFloat16 && column_sum.numel()==n &&
    column_sum.scalar_type()==torch::kInt32 && codes.numel()==k && codes.scalar_type()==torch::kInt8 &&
    row_sum.numel()==1 && row_sum.scalar_type()==torch::kInt32 && output.numel()==n &&
    output.scalar_type()==torch::kBFloat16, "invalid Hadamard GEMV buffers");
  if(bias) TORCH_CHECK(bias->device()==input.device() && bias->is_contiguous() &&
    bias->numel()==n && bias->scalar_type()==torch::kBFloat16, "invalid bias");
  if(debug_value) TORCH_CHECK(debug_value->device()==input.device() && debug_value->is_contiguous() &&
    debug_value->numel()==k && debug_value->scalar_type()==torch::kBFloat16, "invalid debug buffer");
  c10::cuda::CUDAGuard guard(input.device());
  auto stream=at::cuda::getCurrentCUDAStream(input.get_device());
  // K=12288 uses 48 KiB plus a small static reduction area; opt into SM80 shared memory.
  C10_CUDA_CHECK(cudaFuncSetAttribute(hadamard_quant_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,k*sizeof(float)));
  hadamard_quant_kernel<<<1,1024,k*sizeof(float),stream>>>(
    reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()),matrix.data_ptr<int8_t>(),
    reinterpret_cast<__nv_bfloat16 const*>(scale.data_ptr()),codes.data_ptr<int8_t>(),row_sum.data_ptr<int32_t>(),
    debug_value?reinterpret_cast<__nv_bfloat16*>(debug_value->data_ptr()):nullptr,
    groups,power2,1.0f/sqrtf(static_cast<float>(k)));
  int blocks=std::min((n+15)/16,at::cuda::getDeviceProperties(input.get_device())->multiProcessorCount*4);
  encoded_gemv_kernel<<<blocks,512,k,stream>>>(codes.data_ptr<int8_t>(),
    reinterpret_cast<__nv_bfloat16 const*>(scale.data_ptr()),row_sum.data_ptr<int32_t>(),weight.data_ptr<int8_t>(),
    reinterpret_cast<__nv_bfloat16 const*>(weight_scale.data_ptr()),column_sum.data_ptr<int32_t>(),
    bias?reinterpret_cast<__nv_bfloat16 const*>(bias->data_ptr()):nullptr,
    reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),n,k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv", &fused_gemv, "Corrected fused BF16/A8/DP4A/BF16 M=1 (out)");
  m.def("hadamard_gemv", &hadamard_gemv, "Exact Hadamard/static A8 + DP4A (out)");
}
