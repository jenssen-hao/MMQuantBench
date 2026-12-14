"""SM80 BF16-input corrected dynamic/static A8 + affine DP4A GEMV."""
import os
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load


@lru_cache(None)
def extension():
    return load(name="qwen3vl_fused_decode_affine_sm80",
                sources=[str(Path(__file__).with_name("fused_decode_kernel.cu"))],
                extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "--use_fast_math"],
                extra_ldflags=["-static-libstdc++", "-static-libgcc"], with_cuda=True,
                verbose=os.environ.get("FUSED_DECODE_VERBOSE") == "1")


def gemv(input, weight, scale, column_sum, bias=None, static_scale=None, *, out=None, debug=None):
    if out is None:
        out = input.new_empty((1, weight.shape[0]))
    extension().gemv(input, weight, scale, column_sum, bias, static_scale, out,
                     *(debug if debug is not None else (None, None, None)))
    return out


def hadamard_gemv(input, matrix, scale, weight, weight_scale, column_sum, bias,
                   out, codes, row_sum, debug_value=None):
    extension().hadamard_gemv(input, matrix, scale, weight, weight_scale, column_sum,
                              bias, out, codes, row_sum, debug_value)
    return out
