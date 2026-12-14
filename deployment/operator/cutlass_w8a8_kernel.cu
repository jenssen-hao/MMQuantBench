#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cutlass/cutlass.h>
#include <cutlass/bfloat16.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cute/tensor.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace {

using ElementA = int8_t;
using ElementB = int8_t;
using ElementAccumulator = int32_t;
using ElementOutput = int32_t;
using LayoutA = cutlass::layout::RowMajor;
// A contiguous PyTorch [N,K] tensor is column-major when logically viewed as
// CUTLASS B[K,N]: address(B[k,n]) = n*K + k.
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;

using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    4,
    ElementAccumulator,
    ElementAccumulator>;

using CutlassInt8Gemm = cutlass::gemm::device::Gemm<
    ElementA,
    LayoutA,
    ElementB,
    LayoutB,
    ElementOutput,
    LayoutC,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    EpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3,
    16,
    16,
    false,
    cutlass::arch::OpMultiplyAddSaturate>;

// Sm80 EVT epilogue used on Ampere and Ada.  Unlike the traditional
// LinearCombination output op, EVT can independently broadcast M-vector and
// N-vector operands.  This lets the affine correction, row/column scales and
// BF16 conversion happen before the accumulator ever leaves the GEMM kernel.
constexpr int kAffineAlignmentC = 8;
constexpr int kAffineEpilogueStages = 1;
using AffineOutput = cutlass::bfloat16_t;
using AffineScale = cutlass::bfloat16_t;
using AffineOutputTileThreadMap =
    cutlass::epilogue::threadblock::OutputTileThreadLayout<
        cutlass::gemm::GemmShape<128, 128, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>,
        AffineOutput,
        kAffineAlignmentC,
        kAffineEpilogueStages>;

using AffineAccum = cutlass::epilogue::threadblock::VisitorAccFetch;
using AffineRowSum = cutlass::epilogue::threadblock::VisitorColBroadcast<
    AffineOutputTileThreadMap,
    int32_t,
    cute::Stride<cute::_1, cute::_0, int64_t>>;
using AffineColumnSum = cutlass::epilogue::threadblock::VisitorRowBroadcast<
    AffineOutputTileThreadMap,
    int32_t,
    cute::Stride<cute::_0, cute::_1, int64_t>>;
using AffineK = cutlass::epilogue::threadblock::VisitorScalarBroadcast<int32_t>;
using AffineAdd = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::plus,
    int32_t,
    int32_t,
    cutlass::FloatRoundStyle::round_to_nearest>;
using AffineAddRow = cutlass::epilogue::threadblock::Sm80EVT<
    AffineAdd, AffineAccum, AffineRowSum>;
using AffineAddColumn = cutlass::epilogue::threadblock::Sm80EVT<
    AffineAdd, AffineAddRow, AffineColumnSum>;
using AffineCorrected = cutlass::epilogue::threadblock::Sm80EVT<
    AffineAdd, AffineAddColumn, AffineK>;

using AffineScaleA = cutlass::epilogue::threadblock::VisitorColBroadcast<
    AffineOutputTileThreadMap,
    AffineScale,
    cute::Stride<cute::_1, cute::_0, int64_t>>;
using AffineScaleB = cutlass::epilogue::threadblock::VisitorRowBroadcast<
    AffineOutputTileThreadMap,
    AffineScale,
    cute::Stride<cute::_0, cute::_1, int64_t>>;
using AffineMultiplyFloat = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::multiplies,
    float,
    float,
    cutlass::FloatRoundStyle::round_to_nearest>;
using AffineScaleProduct = cutlass::epilogue::threadblock::Sm80EVT<
    AffineMultiplyFloat, AffineScaleA, AffineScaleB>;
using AffineDequantized = cutlass::epilogue::threadblock::Sm80EVT<
    AffineMultiplyFloat, AffineCorrected, AffineScaleProduct>;
using AffineStore = cutlass::epilogue::threadblock::VisitorAuxStore<
    AffineOutputTileThreadMap,
    AffineOutput,
    cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<int64_t, cute::_1, int64_t>>;
using AffineEVT = cutlass::epilogue::threadblock::Sm80EVT<
    AffineStore, AffineDequantized>;

using CutlassAffineKernel =
    typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA,
        LayoutA,
        cutlass::ComplexTransform::kNone,
        16,
        ElementB,
        LayoutB,
        cutlass::ComplexTransform::kNone,
        16,
        AffineOutput,
        LayoutC,
        kAffineAlignmentC,
        ElementAccumulator,
        float,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<128, 128, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>,
        cutlass::gemm::GemmShape<16, 8, 32>,
        AffineEVT,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        3,
        cutlass::arch::OpMultiplyAddSaturate,
        kAffineEpilogueStages>::GemmKernel;
using CutlassAffineW8A8 =
    cutlass::gemm::device::GemmUniversalAdapter<CutlassAffineKernel>;

inline void check_cutlass(cutlass::Status status, char const* operation) {
  if (status != cutlass::Status::kSuccess) {
    throw std::runtime_error(
        std::string(operation) + " failed: " + cutlassGetStatusString(status));
  }
}

template <typename Output, typename ScaleA>
__global__ void dequantize_kernel(
    int32_t const* __restrict__ accumulator,
    ScaleA const* __restrict__ scale_a,
    float const* __restrict__ scale_b,
    Output* __restrict__ output,
    int64_t elements,
    int64_t n,
    bool scale_a_scalar) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  int64_t row = index / n;
  int64_t column = index - row * n;
  int64_t scale_index = scale_a_scalar ? 0 : row;
  float a_scale;
  if constexpr (std::is_same_v<ScaleA, __nv_bfloat16>) {
    a_scale = __bfloat162float(scale_a[scale_index]);
  } else {
    a_scale = scale_a[scale_index];
  }
  float value = static_cast<float>(accumulator[index]) * a_scale * scale_b[column];
  if constexpr (std::is_same_v<Output, __nv_bfloat16>) {
    output[index] = __float2bfloat16_rn(value);
  } else {
    output[index] = __float2half_rn(value);
  }
}

__global__ void dequantize_affine_kernel(
    int32_t const* __restrict__ accumulator,
    int32_t const* __restrict__ row_sum,
    int32_t const* __restrict__ column_sum,
    __nv_bfloat16 const* __restrict__ scale_a,
    __nv_bfloat16 const* __restrict__ scale_b,
    __nv_bfloat16* __restrict__ output,
    int64_t elements,
    int64_t n,
    int64_t k) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  int64_t row = index / n;
  int64_t column = index - row * n;
  // q_u8 - 127 = (q_u8 - 128) + 1 for both operands.
  int32_t corrected =
      accumulator[index] + row_sum[row] + column_sum[column] + static_cast<int32_t>(k);
  float value = static_cast<float>(corrected) *
      __bfloat162float(scale_a[row]) * __bfloat162float(scale_b[column]);
  output[index] = __float2bfloat16_rn(value);
}

__global__ void hadamard_power2_kernel(
    __nv_bfloat16 const* __restrict__ input,
    __nv_bfloat16* __restrict__ output,
    int64_t rows,
    int power2_size,
    float scale) {
  int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  __shared__ float values[1024];
  for (int i = threadIdx.x; i < power2_size; i += blockDim.x) {
    values[i] = __bfloat162float(input[row * power2_size + i]);
  }
  __syncthreads();
  for (int stride = 1; stride < power2_size; stride <<= 1) {
    for (int pair = threadIdx.x; pair < power2_size / 2; pair += blockDim.x) {
      int group = pair / stride;
      int offset = pair - group * stride;
      int left = group * (stride << 1) + offset;
      int right = left + stride;
      float a = values[left];
      float b = values[right];
      values[left] = a + b;
      values[right] = a - b;
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < power2_size; i += blockDim.x) {
    output[row * power2_size + i] = __float2bfloat16_rn(values[i] * scale);
  }
}

__global__ void hadamard_mix_kernel(
    __nv_bfloat16 const* __restrict__ input,
    int8_t const* __restrict__ had_small,
    __nv_bfloat16* __restrict__ output,
    int64_t elements,
    int groups,
    int power2_size) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  int p = static_cast<int>(index % power2_size);
  int64_t group_index = index / power2_size;
  int out_group = static_cast<int>(group_index % groups);
  int64_t row = group_index / groups;
  float sum = 0.0f;
  for (int in_group = 0; in_group < groups; ++in_group) {
    float x = __bfloat162float(
        input[(row * groups + in_group) * power2_size + p]);
    sum += x * static_cast<float>(had_small[out_group * groups + in_group]);
  }
  output[index] = __float2bfloat16_rn(sum);
}

torch::Tensor run_int8_gemm(torch::Tensor const& a, torch::Tensor const& b_nk) {
  int64_t const m64 = a.size(0);
  int64_t const k64 = a.size(1);
  int64_t const n64 = b_nk.size(0);
  auto accumulator = torch::empty({m64, n64}, a.options().dtype(torch::kInt32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device());

  int m = static_cast<int>(m64);
  int n = static_cast<int>(n64);
  int k = static_cast<int>(k64);
  typename CutlassInt8Gemm::Arguments arguments(
      {m, n, k},
      {a.data_ptr<int8_t>(), k},
      {b_nk.data_ptr<int8_t>(), k},
      {accumulator.data_ptr<int32_t>(), n},
      {accumulator.data_ptr<int32_t>(), n},
      {1, 0});

  CutlassInt8Gemm gemm;
  check_cutlass(gemm.can_implement(arguments), "CUTLASS can_implement");
  size_t workspace_size = CutlassInt8Gemm::get_workspace_size(arguments);
  torch::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size > 0) {
    workspace = torch::empty(
        {static_cast<int64_t>(workspace_size)}, a.options().dtype(torch::kUInt8));
    workspace_ptr = workspace.data_ptr();
  }
  check_cutlass(gemm.initialize(arguments, workspace_ptr, stream), "CUTLASS initialize");
  check_cutlass(gemm(stream), "CUTLASS run");
  return accumulator;
}

torch::Tensor run_affine_w8a8_gemm(
    torch::Tensor const& a,
    torch::Tensor const& scale_a,
    torch::Tensor const& row_sum,
    torch::Tensor const& b_nk,
    torch::Tensor const& scale_b,
    torch::Tensor const& column_sum) {
  int64_t const m64 = a.size(0);
  int64_t const k64 = a.size(1);
  int64_t const n64 = b_nk.size(0);
  int m = static_cast<int>(m64);
  int n = static_cast<int>(n64);
  int k = static_cast<int>(k64);
  auto output = torch::empty({m64, n64}, a.options().dtype(torch::kBFloat16));

  typename AffineK::Arguments k_args;
  k_args.scalars[0] = k;

  typename AffineEVT::Arguments callback_args{
      {
          {
              {
                  {
                      {},
                      {row_sum.data_ptr<int32_t>(), 0,
                       {cute::_1{}, cute::_0{}, int64_t(m)}},
                      {}},
                  {column_sum.data_ptr<int32_t>(), 0,
                   {cute::_0{}, cute::_1{}, int64_t(n)}},
                  {}},
              k_args,
              {}},
          {
              {reinterpret_cast<AffineScale const*>(scale_a.data_ptr()),
               AffineScale(0),
               {cute::_1{}, cute::_0{}, int64_t(m)}},
              {reinterpret_cast<AffineScale const*>(scale_b.data_ptr()),
               AffineScale(0),
               {cute::_0{}, cute::_1{}, int64_t(n)}},
              {}},
          {}},
      {reinterpret_cast<AffineOutput*>(output.data_ptr()),
       {int64_t(n), cute::_1{}, int64_t(m64 * n64)}}};

  typename CutlassAffineW8A8::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k},
      1,
      callback_args,
      a.data_ptr<int8_t>(),
      b_nk.data_ptr<int8_t>(),
      nullptr,
      nullptr,
      m64 * k64,
      n64 * k64,
      0,
      0,
      k,
      k,
      0,
      0);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device());
  CutlassAffineW8A8 gemm;
  check_cutlass(gemm.can_implement(arguments), "CUTLASS affine EVT can_implement");
  size_t workspace_size = CutlassAffineW8A8::get_workspace_size(arguments);
  torch::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size > 0) {
    workspace = torch::empty(
        {static_cast<int64_t>(workspace_size)}, a.options().dtype(torch::kUInt8));
    workspace_ptr = workspace.data_ptr();
  }
  check_cutlass(
      gemm.initialize(arguments, workspace_ptr, stream),
      "CUTLASS affine EVT initialize");
  check_cutlass(gemm(stream), "CUTLASS affine EVT run");
  return output;
}

torch::Tensor int8_gemm(torch::Tensor a, torch::Tensor b_nk) {
  TORCH_CHECK(a.is_cuda() && b_nk.is_cuda(), "A and B must be CUDA tensors");
  TORCH_CHECK(a.device() == b_nk.device(), "A and B must be on the same device");
  TORCH_CHECK(a.scalar_type() == torch::kInt8 && b_nk.scalar_type() == torch::kInt8,
      "A and B must be INT8");
  TORCH_CHECK(a.is_contiguous() && b_nk.is_contiguous(), "A and B must be contiguous");
  TORCH_CHECK(a.dim() == 2 && b_nk.dim() == 2 && b_nk.size(1) == a.size(1),
      "A/B must have shapes [M,K] and [N,K]");
  TORCH_CHECK(a.size(1) % 32 == 0, "K must be divisible by 32");
  c10::cuda::CUDAGuard device_guard(a.device());
  return run_int8_gemm(a, b_nk);
}

torch::Tensor dequantize_symmetric(
    torch::Tensor accumulator,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    int64_t output_dtype) {
  TORCH_CHECK(accumulator.is_cuda() && scale_a.is_cuda() && scale_b.is_cuda(),
      "accumulator and scales must be CUDA tensors");
  TORCH_CHECK(accumulator.scalar_type() == torch::kInt32 && accumulator.dim() == 2,
      "accumulator must be INT32 [M,N]");
  TORCH_CHECK((scale_a.scalar_type() == torch::kFloat32 ||
      scale_a.scalar_type() == torch::kBFloat16) &&
      scale_b.scalar_type() == torch::kFloat32,
      "activation scale must be FP32/BF16 and weight scale must be FP32");
  TORCH_CHECK(accumulator.is_contiguous() && scale_a.is_contiguous() &&
      scale_b.is_contiguous(), "dequant inputs must be contiguous");
  int64_t m = accumulator.size(0);
  int64_t n = accumulator.size(1);
  TORCH_CHECK((scale_a.numel() == 1 || scale_a.numel() == m) && scale_b.numel() == n,
      "invalid symmetric scale shape");
  c10::cuda::CUDAGuard device_guard(accumulator.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(accumulator.get_device());
  auto output_type = output_dtype == 0 ? torch::kBFloat16 : torch::kFloat16;
  auto output = torch::empty({m, n}, accumulator.options().dtype(output_type));
  int64_t elements = m * n;
  int threads = 256;
  int blocks = static_cast<int>((elements + threads - 1) / threads);
  bool bf16_scale = scale_a.scalar_type() == torch::kBFloat16;
  if (output_dtype == 0 && bf16_scale) {
    dequantize_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(scale_a.data_ptr()),
        scale_b.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        elements, n, scale_a.numel() == 1);
  } else if (output_dtype == 0) {
    dequantize_kernel<__nv_bfloat16, float><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(), scale_a.data_ptr<float>(),
        scale_b.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        elements, n, scale_a.numel() == 1);
  } else if (bf16_scale) {
    dequantize_kernel<__half, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(scale_a.data_ptr()),
        scale_b.data_ptr<float>(), reinterpret_cast<__half*>(output.data_ptr()),
        elements, n, scale_a.numel() == 1);
  } else {
    dequantize_kernel<__half, float><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(), scale_a.data_ptr<float>(),
        scale_b.data_ptr<float>(), reinterpret_cast<__half*>(output.data_ptr()),
        elements, n, scale_a.numel() == 1);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor dequantize_affine(
    torch::Tensor accumulator,
    torch::Tensor row_sum,
    torch::Tensor column_sum,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    int64_t k) {
  TORCH_CHECK(accumulator.is_cuda() && accumulator.scalar_type() == torch::kInt32 &&
      accumulator.dim() == 2 && accumulator.is_contiguous(),
      "accumulator must be contiguous CUDA INT32 [M,N]");
  int64_t m = accumulator.size(0);
  int64_t n = accumulator.size(1);
  TORCH_CHECK(row_sum.scalar_type() == torch::kInt32 &&
      column_sum.scalar_type() == torch::kInt32 &&
      scale_a.scalar_type() == torch::kBFloat16 &&
      scale_b.scalar_type() == torch::kBFloat16, "invalid affine dequant dtype");
  TORCH_CHECK(row_sum.numel() == m && column_sum.numel() == n &&
      scale_a.numel() == m && scale_b.numel() == n, "invalid affine dequant shape");
  c10::cuda::CUDAGuard device_guard(accumulator.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(accumulator.get_device());
  auto output = torch::empty({m, n}, accumulator.options().dtype(torch::kBFloat16));
  int64_t elements = m * n;
  int threads = 256;
  int blocks = static_cast<int>((elements + threads - 1) / threads);
  dequantize_affine_kernel<<<blocks, threads, 0, stream>>>(
      accumulator.data_ptr<int32_t>(), row_sum.data_ptr<int32_t>(),
      column_sum.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16 const*>(scale_a.data_ptr()),
      reinterpret_cast<__nv_bfloat16 const*>(scale_b.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), elements, n, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor w8a8_gemm(
    torch::Tensor a,
    torch::Tensor scale_a,
    torch::Tensor b_nk,
    torch::Tensor scale_b,
    int64_t output_dtype) {
  TORCH_CHECK(a.is_cuda() && b_nk.is_cuda(), "A and B must be CUDA tensors");
  TORCH_CHECK(scale_a.is_cuda() && scale_b.is_cuda(), "scales must be CUDA tensors");
  TORCH_CHECK(a.scalar_type() == torch::kInt8, "A must be INT8");
  TORCH_CHECK(b_nk.scalar_type() == torch::kInt8, "B must be INT8");
  TORCH_CHECK(scale_a.scalar_type() == torch::kFloat32 ||
      scale_a.scalar_type() == torch::kBFloat16, "scale_a must be FP32 or BF16");
  TORCH_CHECK(scale_b.scalar_type() == torch::kFloat32, "scale_b must be FP32");
  TORCH_CHECK(a.is_contiguous() && b_nk.is_contiguous(), "A and B must be contiguous");
  TORCH_CHECK(scale_a.is_contiguous() && scale_b.is_contiguous(), "scales must be contiguous");
  TORCH_CHECK(a.dim() == 2 && b_nk.dim() == 2, "A and B must be matrices");

  int64_t const m64 = a.size(0);
  int64_t const k64 = a.size(1);
  int64_t const n64 = b_nk.size(0);
  TORCH_CHECK(b_nk.size(1) == k64, "B must have shape [N,K]");
  TORCH_CHECK((scale_a.numel() == 1 || scale_a.numel() == m64) &&
      scale_b.numel() == n64, "invalid scale shape");
  TORCH_CHECK(m64 <= INT32_MAX && n64 <= INT32_MAX && k64 <= INT32_MAX, "shape too large");
  TORCH_CHECK(k64 % 32 == 0, "CUTLASS INT8 Tensor Core GEMM requires K divisible by 32");

  c10::cuda::CUDAGuard device_guard(a.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device());
  auto accumulator = run_int8_gemm(a, b_nk);
  auto output_type = output_dtype == 0 ? torch::kBFloat16 : torch::kFloat16;
  auto output = torch::empty({m64, n64}, a.options().dtype(output_type));

  int64_t elements = m64 * n64;
  int threads = 256;
  int blocks = static_cast<int>((elements + threads - 1) / threads);
  bool bf16_scale = scale_a.scalar_type() == torch::kBFloat16;
  if (output_dtype == 0 && bf16_scale) {
    dequantize_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(scale_a.data_ptr()),
        scale_b.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        elements, n64, scale_a.numel() == 1);
  } else if (output_dtype == 0) {
    dequantize_kernel<__nv_bfloat16, float><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(), scale_a.data_ptr<float>(),
        scale_b.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        elements, n64, scale_a.numel() == 1);
  } else if (bf16_scale) {
    dequantize_kernel<__half, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(scale_a.data_ptr()),
        scale_b.data_ptr<float>(), reinterpret_cast<__half*>(output.data_ptr()),
        elements, n64, scale_a.numel() == 1);
  } else {
    dequantize_kernel<__half, float><<<blocks, threads, 0, stream>>>(
        accumulator.data_ptr<int32_t>(), scale_a.data_ptr<float>(),
        scale_b.data_ptr<float>(), reinterpret_cast<__half*>(output.data_ptr()),
        elements, n64, scale_a.numel() == 1);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor w8a8_affine_gemm(
    torch::Tensor a,
    torch::Tensor scale_a,
    torch::Tensor row_sum,
    torch::Tensor b_nk,
    torch::Tensor scale_b,
    torch::Tensor column_sum) {
  TORCH_CHECK(a.is_cuda() && b_nk.is_cuda(), "A and B must be CUDA tensors");
  TORCH_CHECK(a.scalar_type() == torch::kInt8 && b_nk.scalar_type() == torch::kInt8,
      "A and B must be signed-encoded INT8");
  TORCH_CHECK(scale_a.scalar_type() == torch::kBFloat16 &&
      scale_b.scalar_type() == torch::kBFloat16, "affine scales must be BF16");
  TORCH_CHECK(row_sum.scalar_type() == torch::kInt32 &&
      column_sum.scalar_type() == torch::kInt32, "sums must be INT32");
  TORCH_CHECK(a.is_contiguous() && b_nk.is_contiguous() && scale_a.is_contiguous() &&
      scale_b.is_contiguous() && row_sum.is_contiguous() && column_sum.is_contiguous(),
      "all affine inputs must be contiguous");
  int64_t m = a.size(0);
  int64_t k = a.size(1);
  int64_t n = b_nk.size(0);
  TORCH_CHECK(b_nk.size(1) == k && scale_a.numel() == m && scale_b.numel() == n &&
      row_sum.numel() == m && column_sum.numel() == n, "invalid affine shape");
  TORCH_CHECK(k % 32 == 0, "K must be divisible by 32");

  c10::cuda::CUDAGuard device_guard(a.device());
  return run_affine_w8a8_gemm(a, scale_a, row_sum, b_nk, scale_b, column_sum);
}

torch::Tensor hadamard_power2(torch::Tensor input, int64_t groups64) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kBFloat16 &&
      input.is_contiguous(), "Hadamard input must be contiguous CUDA BF16");
  TORCH_CHECK(input.dim() == 2 && groups64 > 0 && input.size(1) % groups64 == 0,
      "Hadamard input K must be divisible by the positive group count");
  int64_t power2_size64 = input.size(1) / groups64;
  TORCH_CHECK(power2_size64 > 0 && power2_size64 <= 1024 &&
      (power2_size64 & (power2_size64 - 1)) == 0,
      "Hadamard per-group size must be a power of two no larger than 1024");
  TORCH_CHECK(input.size(0) <= INT32_MAX / groups64,
      "Hadamard grid is too large");
  c10::cuda::CUDAGuard device_guard(input.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  auto output = torch::empty_like(input);
  int64_t rows = input.size(0) * groups64;
  int power2_size = static_cast<int>(power2_size64);
  float scale = 1.0f / sqrtf(static_cast<float>(input.size(1)));
  hadamard_power2_kernel<<<static_cast<int>(rows), 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      rows,
      power2_size,
      scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor hadamard_mix(torch::Tensor input, torch::Tensor had_small) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kBFloat16 &&
      input.is_contiguous(), "Hadamard input must be contiguous CUDA BF16");
  TORCH_CHECK(had_small.is_cuda() && had_small.scalar_type() == torch::kInt8 &&
      had_small.is_contiguous() && had_small.dim() == 2 &&
      had_small.size(0) == had_small.size(1),
      "small Hadamard matrix must be contiguous square CUDA INT8");
  TORCH_CHECK(input.device() == had_small.device(),
      "Hadamard input and matrix must be on the same CUDA device");
  int64_t groups64 = had_small.size(0);
  TORCH_CHECK(input.dim() == 2 && input.size(1) % groups64 == 0,
      "Hadamard input K must be divisible by the small matrix order");
  int64_t power2_size64 = input.size(1) / groups64;
  TORCH_CHECK(power2_size64 > 0 && power2_size64 <= 1024 &&
      (power2_size64 & (power2_size64 - 1)) == 0,
      "Hadamard per-group size must be a power of two no larger than 1024");
  c10::cuda::CUDAGuard device_guard(input.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  auto output = torch::empty_like(input);
  int64_t elements = input.numel();
  TORCH_CHECK(elements <= static_cast<int64_t>(INT32_MAX) * 256,
      "Hadamard mixing grid is too large");
  int blocks = static_cast<int>((elements + 255) / 256);
  hadamard_mix_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()),
      had_small.data_ptr<int8_t>(),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      elements,
      static_cast<int>(groups64),
      static_cast<int>(power2_size64));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor hadamard_1024(torch::Tensor input) {
  TORCH_CHECK(input.dim() == 2 && input.size(1) == 12288,
      "Hadamard input must have shape [M,12288]");
  return hadamard_power2(input, 12);
}

torch::Tensor hadamard_mix12(torch::Tensor input, torch::Tensor had12) {
  TORCH_CHECK(had12.dim() == 2 && had12.size(0) == 12 && had12.size(1) == 12,
      "had12 must have shape [12,12]");
  return hadamard_mix(input, had12);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("int8_gemm", &int8_gemm, "CUTLASS INT8 GEMM returning INT32");
  module.def("dequantize_symmetric", &dequantize_symmetric, "Symmetric BF16/FP16 dequant");
  module.def("dequantize_affine", &dequantize_affine, "Affine BF16 dequant");
  module.def("w8a8_gemm", &w8a8_gemm, "CUTLASS W8A8 GEMM");
  module.def("w8a8_affine_gemm", &w8a8_affine_gemm, "CUTLASS affine W8A8 GEMM");
  module.def("hadamard_1024", &hadamard_1024, "BF16 1024-point Hadamard stage");
  module.def("hadamard_mix12", &hadamard_mix12, "BF16 12-way Hadamard mixing");
  module.def("hadamard_power2", &hadamard_power2, "BF16 grouped power-of-two Hadamard stage");
  module.def("hadamard_mix", &hadamard_mix, "BF16 small-matrix Hadamard mixing stage");
}
