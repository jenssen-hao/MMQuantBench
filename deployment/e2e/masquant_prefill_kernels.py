"""Indexed MASQuant transforms/quantization and BF16 output assembly.

The BF16 boundary after smoothing is intentional. Quantization, storage codes,
scales and sums match corrected Track 5; projection-specific scales stay separate.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _split_quant(X, Smooth, Indices, Q, Scale, Sum, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    source = tl.load(Indices + row)
    col = tl.arange(0, B)
    x = tl.load(X + source * K + col, col < K, 0).to(tl.float32)
    smooth = tl.load(Smooth + col, col < K, 1).to(tl.float32)
    # Match smooth_slice: FP32 divide, then materialize BF16 before absmax.
    value = (x / smooth).to(tl.bfloat16).to(tl.float32)
    value = tl.where(col < K, value, 0.)
    scale = tl.maximum(tl.max(tl.abs(value), 0) / 127., 1.e-8)
    logical = libdevice.rint(value / scale)
    code = (tl.minimum(127., tl.maximum(-127., logical)).to(tl.int32) - 1).to(tl.int8)
    tl.store(Q + row * K + col, code, col < K)
    tl.store(Scale + row, scale)
    tl.store(Sum + row, tl.sum(tl.where(col < K, code.to(tl.int32), 0), 0))


@triton.jit
def _cmc_quant(X, TextScale, VisionScale, TextIndices, VisionIndices, Q, Scale, Sum,
               VisionInput, K: tl.constexpr, TextRows: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    if row < TextRows:
        source = tl.load(TextIndices + row)
        smooth = tl.load(TextScale + col, col < K, 1).to(tl.float32)
    else:
        source = tl.load(VisionIndices + row - TextRows)
        smooth = tl.load(VisionScale + col, col < K, 1).to(tl.float32)
    x = tl.load(X + source * K + col, col < K, 0).to(tl.float32)
    # torch BF16 division uses a correctly rounded FP32 divide followed by BF16.
    value_bf16 = tl.div_rn(x, smooth).to(tl.bfloat16)
    value = tl.where(col < K, value_bf16.to(tl.float32), 0.)
    scale = tl.maximum(tl.max(tl.abs(value), 0) / 127., 1.e-8)
    logical = libdevice.rint(value / scale)
    code = (tl.minimum(127., tl.maximum(-127., logical)).to(tl.int32) - 1).to(tl.int8)
    tl.store(Q + source * K + col, code, col < K)
    tl.store(Scale + source, scale)
    tl.store(Sum + source, tl.sum(tl.where(col < K, code.to(tl.int32), 0), 0))
    if row >= TextRows:
        tl.store(VisionInput + (row - TextRows) * K + col, value_bf16, col < K)


@triton.jit
def _split_output(Text, Vision, TextIndices, VisionIndices, Bias, Output,
                  N: tl.constexpr, TextRows: tl.constexpr, Rows: tl.constexpr,
                  HasBias: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    if row < TextRows:
        destination = tl.load(TextIndices + row)
        value = tl.load(Text + row * N + col, col < N, 0).to(tl.float32)
    else:
        destination = tl.load(VisionIndices + row - TextRows)
        value = tl.load(Vision + (row - TextRows) * N + col, col < N, 0).to(tl.float32)
    if HasBias:
        value += tl.load(Bias + col, col < N, 0).to(tl.float32)
    tl.store(Output + destination * N + col, value, col < N)


@triton.jit
def _cmc_output(Output, Correction, TextIndices, VisionIndices, Bias,
                N: tl.constexpr, TextRows: tl.constexpr, HasBias: tl.constexpr,
                HasCorrection: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    if row < TextRows:
        destination = tl.load(TextIndices + row)
    else:
        destination = tl.load(VisionIndices + row - TextRows)
    value = tl.load(Output + destination * N + col, col < N, 0).to(tl.float32)
    if HasBias:
        value = (value + tl.load(Bias + col, col < N, 0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if HasCorrection:
        if row >= TextRows:
            value += tl.load(Correction + (row - TextRows) * N + col, col < N, 0).to(tl.float32)
    tl.store(Output + destination * N + col, value, col < N)


class PrefillWorkspace:
    """One stream-ordered arena shared across layers; no retained BF16 activations."""
    def __init__(self, device, max_width, capacity=335):
        self.capacity = capacity
        self.max_width = max_width
        self.codes = torch.empty(capacity * max_width, device=device, dtype=torch.int8)
        self.scale = torch.empty(capacity, device=device, dtype=torch.bfloat16)
        self.row_sum = torch.empty(capacity, device=device, dtype=torch.int32)
        self.vision = torch.empty(capacity * max_width, device=device, dtype=torch.bfloat16)

    def buffers(self, rows, width, vision_rows=0):
        if rows > self.capacity or width > self.max_width:
            raise ValueError("input exceeds MASQuant prefill workspace; no fallback")
        return (self.codes[:rows * width].view(rows, width), self.scale[:rows],
                self.row_sum[:rows], self.vision[:vision_rows * width].view(vision_rows, width))


def split_quant(input, smooth, indices, workspace):
    rows, width = indices.numel(), input.shape[1]
    q, scale, sums, _ = workspace.buffers(rows, width)
    if rows:
        _split_quant[(rows,)](input, smooth, indices, q, scale, sums,
                              K=width, B=triton.next_power_of_2(width), num_warps=8)
    return q, scale, sums


def cmc_quant(input, text_scale, vision_scale, routing, workspace):
    rows, width = input.shape
    q, scale, sums, vision = workspace.buffers(rows, width, routing.vision_rows)
    _cmc_quant[(rows,)](input, text_scale, vision_scale, routing.text_indices,
                        routing.vision_indices, q, scale, sums, vision, K=width,
                        TextRows=routing.text_rows, B=triton.next_power_of_2(width), num_warps=8)
    return q, scale, sums, vision


def split_output(text, vision, routing, bias, rows, width):
    prototype = text if text is not None else vision
    output = prototype.new_empty((rows, width))
    _split_output[(rows, triton.cdiv(width, 512))](
        text if text is not None else prototype, vision if vision is not None else prototype,
        routing.text_indices, routing.vision_indices, bias, output, N=width,
        TextRows=routing.text_rows, Rows=rows, HasBias=bias is not None, B=512)
    return output


def cmc_output(output, correction, routing, bias):
    if bias is not None or correction is not None:
        _cmc_output[(output.shape[0], triton.cdiv(output.shape[1], 512))](
            output, correction, routing.text_indices, routing.vision_indices, bias,
            N=output.shape[1], TextRows=routing.text_rows, HasBias=bias is not None,
            HasCorrection=correction is not None, B=512)
    return output
