"""Independent SM80 smooth/quant/GEMV fusion for MASQuant text decode."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load


@lru_cache(None)
def extension():
    return load(name="qwen3vl_masquant_smooth_decode_sm80",
                sources=[str(Path(__file__).with_name("masquant_decode_kernel.cu"))],
                extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "--use_fast_math"],
                extra_ldflags=["-static-libstdc++", "-static-libgcc"], with_cuda=True)


def smooth_gemv(input, smooth, weight, scale, sums, bias, out, *, round_divide=False, debug=None):
    extension().gemv(input, smooth, weight, scale, sums, bias, out, round_divide,
                     *(debug if debug is not None else (None, None, None)))
    return out
