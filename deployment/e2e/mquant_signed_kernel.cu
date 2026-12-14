#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>

template<int Warps>
__global__ void signed_static_gemv(
    __nv_bfloat16 const* input, __nv_bfloat16 const* scale_a,
    int8_t const* weight, float const* scale_w, __nv_bfloat16 const* bias,
    __nv_bfloat16* output, int n, int k, int8_t* debug_codes) {
  extern __shared__ int packed[];
  float sa = __bfloat162float(scale_a[0]);
  for (int i = threadIdx.x; i < k/4; i += blockDim.x) {
    unsigned word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float divided = __fdiv_rn(__bfloat162float(input[4*i+j]), sa);
      int q = __float2int_rn(fmaxf(-128.f, fminf(127.f, divided)));
      word |= static_cast<unsigned>(static_cast<uint8_t>(q)) << (8*j);
    }
    packed[i] = static_cast<int>(word);
    if (debug_codes && blockIdx.x == 0) reinterpret_cast<int*>(debug_codes)[i] = word;
  }
  __syncthreads();
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  auto words = reinterpret_cast<int const*>(weight);
  for (int row = blockIdx.x*Warps + warp; row < n; row += gridDim.x*Warps) {
    int accumulator = 0;
    for (int i = lane; i < k/4; i += 32)
      accumulator = __dp4a(packed[i], words[row*(k/4)+i], accumulator);
    for (int offset = 16; offset; offset >>= 1)
      accumulator += __shfl_down_sync(0xffffffff, accumulator, offset);
    if (lane == 0) {
      // Match signed CUTLASS's FP32 epilogue order; preserve GPTQ FP32 scales.
      float value = __fmul_rn(__fmul_rn(static_cast<float>(accumulator), sa), scale_w[row]);
      auto result = __float2bfloat16_rn(value);
      if (bias) result = __float2bfloat16_rn(__bfloat162float(result) + __bfloat162float(bias[row]));
      output[row] = result;
    }
  }
}

void gemv(torch::Tensor input, torch::Tensor scale_a, torch::Tensor weight,
          torch::Tensor scale_w, c10::optional<torch::Tensor> bias,
          torch::Tensor output, c10::optional<torch::Tensor> codes) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type()==torch::kBFloat16 &&
              input.dim()==2 && input.size(0)==1 && input.is_contiguous(), "expected CUDA BF16 [1,K]");
  int64_t k=input.size(1), n=weight.size(0);
  TORCH_CHECK(k>0 && k<=16384 && k%32==0 && n>0 && n<=INT32_MAX, "unsupported shape");
  TORCH_CHECK(weight.dim()==2 && weight.size(1)==k && weight.scalar_type()==torch::kInt8,
              "expected signed INT8 [N,K]");
  TORCH_CHECK(scale_a.scalar_type()==torch::kBFloat16 && scale_a.numel()==1 &&
              scale_w.scalar_type()==torch::kFloat32 && scale_w.dim()==1 && scale_w.numel()==n,
              "expected original BF16 activation / FP32 GPTQ weight scales");
  TORCH_CHECK(output.scalar_type()==torch::kBFloat16 && output.dim()==2 &&
              output.size(0)==1 && output.size(1)==n, "invalid output");
  for (auto const& tensor : {scale_a, weight, scale_w, output})
    TORCH_CHECK(tensor.device()==input.device() && tensor.is_contiguous(), "device/layout mismatch");
  if (bias) TORCH_CHECK(bias->device()==input.device() && bias->is_contiguous() &&
      bias->scalar_type()==torch::kBFloat16 && bias->numel()==n, "invalid bias");
  if (codes) TORCH_CHECK(codes->device()==input.device() && codes->is_contiguous() &&
      codes->scalar_type()==torch::kInt8 && codes->numel()==k, "invalid debug codes");
  c10::cuda::CUDAGuard guard(input.device());
  auto stream=at::cuda::getCurrentCUDAStream(input.get_device());
  auto a=reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr());
  auto sa=reinterpret_cast<__nv_bfloat16 const*>(scale_a.data_ptr());
  auto b=bias ? reinterpret_cast<__nv_bfloat16 const*>(bias->data_ptr()) : nullptr;
  auto out=reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
  auto debug=codes ? codes->data_ptr<int8_t>() : nullptr;
  if (n>=8192) {
    signed_static_gemv<16><<<std::min<int64_t>(432,(n+15)/16),512,k,stream>>>(
        a,sa,weight.data_ptr<int8_t>(),scale_w.data_ptr<float>(),b,out,n,k,debug);
  } else {
    signed_static_gemv<8><<<std::min<int64_t>(432,(n+7)/8),256,k,stream>>>(
        a,sa,weight.data_ptr<int8_t>(),scale_w.data_ptr<float>(),b,out,n,k,debug);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("gemv", &gemv); }
