"""Benchmark BF16 and modular algorithm-level low-precision inference paths.

Examples:
    python benchmark_all.py
    python benchmark_all.py --targets bf16 mbq_qig mquant --layer qkv
    python benchmark_all.py --targets bf16 masquant --m 1 128 711

The MBQ/QIG, MASQuant-prepacked and MQuant paths report both a separately
measured stage breakdown and an independently measured end-to-end latency.
W8A8 algorithm paths use CUTLASS. Optional ``*_w4a8_qqq`` targets are
implemented in ``qqq_w4a8.algorithm_benchmark`` and use the QQQ W4A8 backend.

Random weight/scale generation and prepacking are offline preprocessing and
are intentionally not timed. No calibration is performed.
"""

from __future__ import annotations

# Support both repository-root module commands and direct script execution.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import csv
import gc
import statistics
import subprocess
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as torch_functional

from deployment.operator.qwen3vl_linear_shapes import (
    ALL_LINEAR_SHAPES,
    LEGACY_8B_LINEAR_SHAPES,
    LinearShape,
)


LAYERS = LEGACY_8B_LINEAR_SHAPES

TARGETS = (
    "bf16",
    "cutlass_w8a8",
    "mbq_qig",
    "masquant",
    "masquant_cmc",
    "mquant",
    "triton_w4a8",
    "triton_w8a8",
    "mbq_qig_w4a8_qqq",
    "masquant_w4a8_qqq",
    "masquant_cmc_w4a8_qqq",
    "mquant_w4a8_qqq",
)


def _load_operator_backends() -> None:
    """Load CUDA/Triton backends after CLI parsing and the CUDA availability check."""
    global aligned_cmc_rank, affine_per_token_quantize, cmc_compensate
    global make_hadamard_matrix, mquant_down_hadamard_config, modality_sizes
    global smooth_slice, static_affine_quantize
    global cutlass_affine_w8a8_gemm, hadamard_mix, hadamard_power2
    global benchmark_qqq_algorithms
    global quantize_activation_w4, quantize_weight_w4, w4a8_gemm
    global quantize_activation_w8, quantize_weight_w8, w8a8_gemm

    from deployment.operator.algorithm_kernels import (
        aligned_cmc_rank,
        affine_per_token_quantize,
        cmc_compensate,
        make_hadamard_matrix,
        mquant_down_hadamard_config,
        modality_sizes,
        smooth_slice,
        static_affine_quantize,
    )
    from deployment.operator.cutlass_w8a8 import (
        cutlass_affine_w8a8_gemm,
        hadamard_mix,
        hadamard_power2,
    )
    from deployment.operator.qqq_w4a8.algorithm_benchmark import benchmark_qqq_algorithms
    from deployment.operator.w4a8_linear import (
        quantize_activation as quantize_activation_w4,
        quantize_weight as quantize_weight_w4,
        w4a8_gemm,
    )
    from deployment.operator.w8a8_linear import (
        quantize_activation as quantize_activation_w8,
        quantize_weight as quantize_weight_w8,
        w8a8_gemm,
    )

# Configured by main(). A short idle interval between measured objects reduces
# cross-target temperature/clock carry-over without entering measured CUDA time.
BENCHMARK_COOLDOWN_SECONDS = 0.0
BENCHMARK_MIN_WARMUP_SECONDS = 0.0
BENCHMARK_SM_CLOCK_MHZ = 1095
BENCHMARK_MEMORY_CLOCK_MHZ = 1512
REFERENCE_SM_CLOCK_MHZ = 1410
# Dense A800 reference rates at the 1410 MHz boost clock used for Track 5.
REFERENCE_BF16_PEAK_TFLOPS = 312.0
REFERENCE_INT8_PEAK_TOPS = 624.0


def locked_compute_peaks(sm_clock_mhz: int) -> tuple[float, float]:
    ratio = sm_clock_mhz / REFERENCE_SM_CLOCK_MHZ
    return REFERENCE_BF16_PEAK_TFLOPS * ratio, REFERENCE_INT8_PEAK_TOPS * ratio


def query_gpu_clocks(device_index: int) -> tuple[int, int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(device_index),
            "--query-gpu=clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    sm, memory = (int(value.strip()) for value in output.split(","))
    return sm, memory


def validate_gpu_clocks(
    device_index: int, expected_sm: int, expected_memory: int, tolerance: int
) -> tuple[int, int]:
    actual_sm, actual_memory = query_gpu_clocks(device_index)
    if abs(actual_sm - expected_sm) > tolerance:
        raise RuntimeError(
            f"GPU SM clock is {actual_sm} MHz; expected {expected_sm}±{tolerance} MHz"
        )
    if abs(actual_memory - expected_memory) > tolerance:
        raise RuntimeError(
            f"GPU memory clock is {actual_memory} MHz; expected "
            f"{expected_memory}±{tolerance} MHz"
        )
    return actual_sm, actual_memory


def make_symmetric_w8_weight(n: int, k: int, device: torch.device):
    weight = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
    scale = torch.empty(n, device=device, dtype=torch.float32).uniform_(5.0e-4, 2.0e-3)
    return weight, scale


def make_affine_w8_weight(n: int, k: int, device: torch.device):
    # Stored value is uint8_q - 128, while MASQuant zero-point is 127.
    weight = torch.randint(-128, 127, (n, k), device=device, dtype=torch.int8)
    scale = torch.empty(n, device=device, dtype=torch.float32).uniform_(5.0e-4, 2.0e-3)
    scale = scale.to(torch.bfloat16)
    column_sum = weight.to(torch.int32).sum(dim=1).to(torch.int32)
    return weight, scale, column_sum


def quantize_affine_w8_weight(weight_nk: torch.Tensor):
    """Offline centered-affine W8 quantization for a floating ``[N,K]`` weight."""
    scale = (
        weight_nk.float().abs().amax(dim=1).clamp_min_(1.0e-8) / 127.0
    ).to(torch.bfloat16)
    normalized = weight_nk.float() / scale.float()[:, None]
    rounded = torch.where(normalized >= 0.0, normalized + 0.5, normalized - 0.5)
    q_unsigned = (rounded + 127.0).clamp_(0.0, 254.0).to(torch.int16)
    encoded = (q_unsigned - 128).to(torch.int8).contiguous()
    column_sum = encoded.to(torch.int32).sum(dim=1).to(torch.int32)
    return encoded, scale.contiguous(), column_sum.contiguous()


def elapsed_ms(fn: Callable[[], object], warmup: int, iters: int) -> float:
    """Measure average GPU time with CUDA events on the current stream."""
    torch.cuda.synchronize()
    if BENCHMARK_COOLDOWN_SECONDS:
        time.sleep(BENCHMARK_COOLDOWN_SECONDS)
    warmup_start = time.perf_counter()
    completed = 0
    while completed < warmup or (
        time.perf_counter() - warmup_start < BENCHMARK_MIN_WARMUP_SECONDS
    ):
        for _ in range(max(warmup, 1)):
            fn()
        completed += max(warmup, 1)
        torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def paired_elapsed_ms(
    first_fn: Callable[[], object],
    second_fn: Callable[[], object],
    warmup: int,
    iters: int,
    repeats: int,
) -> tuple[float, float, float, float]:
    """Alternating AB/BA measurement with per-object cooldown and medians."""
    first_samples: list[float] = []
    second_samples: list[float] = []
    for repeat in range(repeats):
        order = (
            ((first_fn, first_samples), (second_fn, second_samples))
            if repeat % 2 == 0
            else ((second_fn, second_samples), (first_fn, first_samples))
        )
        for fn, samples in order:
            samples.append(elapsed_ms(fn, warmup, iters))
    first_median = statistics.median(first_samples)
    second_median = statistics.median(second_samples)
    first_mad = statistics.median(abs(v - first_median) for v in first_samples)
    second_mad = statistics.median(abs(v - second_median) for v in second_samples)
    return first_median, second_median, first_mad, second_mad


def profile_cuda_stages(
    fn: Callable[[list[torch.cuda.Event] | None], object],
    stage_names: tuple[str, ...],
    warmup: int,
    iters: int,
) -> dict[str, float]:
    """Profile stage boundaries inside one pipeline timeline.

    ``fn`` records each supplied boundary event immediately after its stage.
    The returned intervals partition the same instrumented E2E timeline, so
    their sum is internally consistent by construction.
    """
    torch.cuda.synchronize()
    if BENCHMARK_COOLDOWN_SECONDS:
        time.sleep(BENCHMARK_COOLDOWN_SECONDS)
    warmup_start = time.perf_counter()
    completed = 0
    while completed < warmup or (
        time.perf_counter() - warmup_start < BENCHMARK_MIN_WARMUP_SECONDS
    ):
        for _ in range(max(warmup, 1)):
            fn(None)
        completed += max(warmup, 1)
        torch.cuda.synchronize()
    event_rows = [
        [torch.cuda.Event(enable_timing=True) for _ in range(len(stage_names) + 1)]
        for _ in range(iters)
    ]
    for events in event_rows:
        events[0].record()
        fn(events[1:])
    event_rows[-1][-1].synchronize()
    values = {
        name: sum(events[index].elapsed_time(events[index + 1]) for events in event_rows)
        / iters
        for index, name in enumerate(stage_names)
    }
    values["profiled_total"] = sum(values.values())
    return values


def scale_breakdown_to_e2e(
    profile: dict[str, float], e2e_ms: float, all_stages: tuple[str, ...]
) -> dict[str, float]:
    """Map same-timeline stage shares onto the uninstrumented E2E latency."""
    total = profile["profiled_total"]
    return {
        stage: (profile.get(stage, 0.0) / total * e2e_ms if total else 0.0)
        for stage in all_stages
    }


def record_boundary(events: list[torch.cuda.Event] | None, index: int) -> None:
    if events is not None:
        events[index].record()


@torch.inference_mode()
def benchmark_shape(
    shape: LinearShape,
    m: int,
    group_size: int,
    warmup: int,
    iters: int,
    device: torch.device,
    targets: tuple[str, ...],
    cmc_rank_ratio: float,
    cmc_rank_alignment: int,
    cmc_pair_repeats: int,
) -> dict[str, object]:
    # torch.mm requires both operands in [M,K] @ [K,N] layout. Keeping weight
    # in this layout also makes the BF16 comparison explicit and reproducible.
    x = torch.randn((m, shape.k), device=device, dtype=torch.bfloat16)
    weight_kn = torch.randn(
        (shape.k, shape.n), device=device, dtype=torch.bfloat16
    ) / shape.k**0.5

    need_w4 = "triton_w4a8" in targets
    need_triton_w8 = "triton_w8a8" in targets
    need_cutlass_w8 = "cutlass_w8a8" in targets
    need_mbq = "mbq_qig" in targets
    need_mas = "masquant" in targets or "masquant_cmc" in targets
    need_mas_cmc = "masquant_cmc" in targets
    need_mquant = "mquant" in targets
    need_qqq_mquant = "mquant_w4a8_qqq" in targets
    mquant_had_config = (
        mquant_down_hadamard_config(shape.k)
        if shape.mquant_down_hadamard and (need_mquant or need_qqq_mquant)
        else None
    )

    # Weight quantization is offline and excluded from all measured times.
    if need_w4:
        packed_weight_w4, weight_scale_w4 = quantize_weight_w4(
            weight_kn.t().contiguous(), group_size=group_size
        )
        q_w4, token_scale_w4 = quantize_activation_w4(x)
    if need_triton_w8:
        quantized_weight_w8, weight_scale_w8 = quantize_weight_w8(
            weight_kn.t().contiguous()
        )
        q_w8, token_scale_w8 = quantize_activation_w8(x)
    if need_cutlass_w8:
        cutlass_weight, cutlass_weight_scale, cutlass_weight_column_sum = (
            quantize_affine_w8_weight(weight_kn.t().contiguous())
        )
        cutlass_q, cutlass_activation_scale, cutlass_row_sum = (
            affine_per_token_quantize(x)
        )

    if need_mbq:
        mbq_weight, mbq_weight_scale, mbq_weight_column_sum = make_affine_w8_weight(
            shape.n, shape.k, device
        )
        mbq_q, mbq_activation_scale, mbq_row_sum = affine_per_token_quantize(x)

    if need_mas:
        mas_sizes = modality_sizes(m)
        mas_offsets = (0, mas_sizes[0], mas_sizes[0] + mas_sizes[1], m)
        mas_active = tuple(index for index, size in enumerate(mas_sizes) if size > 0)
        mas_input_slices = tuple(
            x[mas_offsets[index] : mas_offsets[index + 1]] for index in mas_active
        )
        # Positive, nontrivial BF16 smooth scales. Weight smoothing/packing is
        # represented by three already-prepacked random affine INT8 weights.
        smooth_scales = torch.empty(
            (3, shape.k), device=device, dtype=torch.float32
        ).uniform_(0.5, 2.0).to(torch.bfloat16)
        mas_weights = tuple(
            make_affine_w8_weight(shape.n, shape.k, device) for _ in range(3)
        )
        mas_active_weights = tuple(mas_weights[index] for index in mas_active)
        mas_branches = tuple(
            smooth_slice(value, smooth_scales[index])
            for index, value in zip(mas_active, mas_input_slices)
        )
        mas_quantized = tuple(affine_per_token_quantize(v) for v in mas_branches)
        mas_outputs = tuple(
            cutlass_affine_w8a8_gemm(q, s, rs, w, ws, cs)
            for (q, s, rs), (w, ws, cs) in zip(mas_quantized, mas_active_weights)
        )
        if len(mas_outputs) > 1:
            torch.cat(mas_outputs, dim=0)

        if need_mas_cmc:
            mas_cmc_rank = aligned_cmc_rank(
                shape.k, shape.n, cmc_rank_ratio, cmc_rank_alignment
            )
            mas_active_cmc = tuple(index for index in mas_active if index != 0)
            mas_active_positions = {
                modality: position for position, modality in enumerate(mas_active)
            }
            mas_cmc_factors = {
                modality: (
                    torch.randn(
                        (shape.k, mas_cmc_rank), device=device, dtype=torch.bfloat16
                    ),
                    torch.randn(
                        (mas_cmc_rank, shape.n), device=device, dtype=torch.bfloat16
                    ),
                )
                for modality in mas_active_cmc
            }
            mas_cmc_hidden = {
                modality: torch.mm(
                    mas_branches[mas_active_positions[modality]],
                    mas_cmc_factors[modality][0],
                )
                for modality in mas_active_cmc
            }
            mas_cmc_corrections = {
                modality: torch.mm(
                    mas_cmc_hidden[modality], mas_cmc_factors[modality][1]
                )
                for modality in mas_active_cmc
            }

    if need_mquant:
        mquant_k = (
            mquant_had_config.effective_k if mquant_had_config else shape.k
        )
        mquant_weight, mquant_weight_scale, mquant_weight_column_sum = make_affine_w8_weight(
            shape.n, mquant_k, device
        )
        # Synthetic static scalar; no calibration step is performed or timed.
        mquant_activation_scale = torch.empty(
            1, device=device, dtype=torch.float32
        ).uniform_(0.01, 0.02).to(torch.bfloat16)
        if mquant_had_config:
            mquant_had_small = make_hadamard_matrix(
                mquant_had_config.groups, device
            )
            mquant_padded_input = (
                torch_functional.pad(
                    x, (0, mquant_had_config.effective_k - shape.k)
                )
                if mquant_had_config.effective_k != shape.k
                else x
            )
            mquant_h_power2 = hadamard_power2(
                mquant_padded_input, mquant_had_config.groups
            )
            mquant_input = hadamard_mix(mquant_h_power2, mquant_had_small)
        else:
            mquant_input = x
        mquant_q, mquant_row_sum = static_affine_quantize(
            mquant_input, mquant_activation_scale
        )
        mquant_activation_row_scale = mquant_activation_scale.expand(m).contiguous()
        cutlass_affine_w8a8_gemm(
            mquant_q,
            mquant_activation_row_scale,
            mquant_row_sum,
            mquant_weight,
            mquant_weight_scale,
            mquant_weight_column_sum,
        )

    # Compile/autotune before timing. In particular, Triton's autotune runs only
    # on this first call and must not be charged to steady-state GEMM latency.
    if "bf16" in targets:
        torch.mm(x, weight_kn)
    if "cutlass_w8a8" in targets:
        cutlass_affine_w8a8_gemm(
            cutlass_q,
            cutlass_activation_scale,
            cutlass_row_sum,
            cutlass_weight,
            cutlass_weight_scale,
            cutlass_weight_column_sum,
        )
    if "triton_w4a8" in targets:
        w4a8_gemm(
            q_w4,
            token_scale_w4,
            packed_weight_w4,
            weight_scale_w4,
            group_size=group_size,
            output_dtype=torch.bfloat16,
        )
    if "triton_w8a8" in targets:
        w8a8_gemm(
            q_w8,
            token_scale_w8,
            quantized_weight_w8,
            weight_scale_w8,
            output_dtype=torch.bfloat16,
        )
    torch.cuda.synchronize()

    operations = 2.0 * m * shape.n * shape.k
    print(f"{shape.name}  M={m} K={shape.k} N={shape.n}")
    result = {
        "model": shape.model,
        "linear_type": shape.linear_type,
        "layer": shape.name,
        "M": m,
        "K": shape.k,
        "N": shape.n,
        "group_size": group_size,
        "warmup": warmup,
        "iters": iters,
        "cooldown_ms": BENCHMARK_COOLDOWN_SECONDS * 1000.0,
        "min_warmup_ms": BENCHMARK_MIN_WARMUP_SECONDS * 1000.0,
        "targets": ",".join(targets),
        "locked_sm_clock_mhz": BENCHMARK_SM_CLOCK_MHZ,
        "locked_memory_clock_mhz": BENCHMARK_MEMORY_CLOCK_MHZ,
        "reference_sm_clock_mhz": REFERENCE_SM_CLOCK_MHZ,
        "reference_bf16_peak_tflops": REFERENCE_BF16_PEAK_TFLOPS,
        "reference_int8_peak_tops": REFERENCE_INT8_PEAK_TOPS,
        "bf16_peak_tflops": locked_compute_peaks(BENCHMARK_SM_CLOCK_MHZ)[0],
        "int8_mma_peak_tops": locked_compute_peaks(BENCHMARK_SM_CLOCK_MHZ)[1],
    }

    bf16_ms = None
    if "bf16" in targets:
        bf16_ms = elapsed_ms(lambda: torch.mm(x, weight_kn), warmup, iters)
        bf16_tops = operations / (bf16_ms * 1.0e9)
        result.update(bf16_ms=bf16_ms, bf16_tops=bf16_tops, bf16_speedup=1.0)
        print(
            f"  BF16          : total={bf16_ms:8.4f} ms, "
            f"TOPS={bf16_tops:8.2f}, speedup=1.000x"
        )

    # QQQ-specific preparation, fused W4A8 GEMM epilogue, stage profiling and
    # CSV fields live in one isolated module. benchmark_all only supplies the
    # shared input, timing primitives and BF16 baseline.
    result.update(
        benchmark_qqq_algorithms(
            x=x,
            layer_name=shape.name,
            n=shape.n,
            bf16_ms=bf16_ms,
            targets=targets,
            warmup=warmup,
            iters=iters,
            elapsed_ms=elapsed_ms,
            paired_elapsed_ms=paired_elapsed_ms,
            profile_cuda_stages=profile_cuda_stages,
            scale_breakdown_to_e2e=scale_breakdown_to_e2e,
            record_boundary=record_boundary,
            cmc_rank_ratio=cmc_rank_ratio,
            cmc_rank_alignment=cmc_rank_alignment,
            cmc_pair_repeats=cmc_pair_repeats,
            mquant_hadamard_config=mquant_had_config,
        )
    )

    triton_w8_quant_ms = None
    if need_triton_w8:
        triton_w8_quant_ms = elapsed_ms(
            lambda: quantize_activation_w8(x), warmup, iters
        )

    if "cutlass_w8a8" in targets:
        cutlass_quant_ms = elapsed_ms(
            lambda: affine_per_token_quantize(x), warmup, iters
        )
        gemm_ms = elapsed_ms(
            lambda: cutlass_affine_w8a8_gemm(
                cutlass_q,
                cutlass_activation_scale,
                cutlass_row_sum,
                cutlass_weight,
                cutlass_weight_scale,
                cutlass_weight_column_sum,
            ),
            warmup,
            iters,
        )
        total_ms = cutlass_quant_ms + gemm_ms
        gemm_tops = operations / (gemm_ms * 1.0e9)
        total_tops = operations / (total_ms * 1.0e9)
        speedup = bf16_ms / total_ms if bf16_ms is not None else None
        result.update(
            cutlass_w8a8_quant_ms=cutlass_quant_ms,
            cutlass_w8a8_gemm_ms=gemm_ms,
            cutlass_w8a8_total_ms=total_ms,
            cutlass_w8a8_gemm_tops=gemm_tops,
            cutlass_w8a8_total_tops=total_tops,
            cutlass_w8a8_speedup_vs_bf16=speedup,
        )
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  CUTLASS W8A8  : affine_quant={cutlass_quant_ms:8.4f} ms, "
            f"fused_gemm_epi={gemm_ms:8.4f} ms, "
            f"total={total_ms:8.4f} ms, GEMM TOPS={gemm_tops:8.2f}, "
            f"E2E TOPS={total_tops:8.2f}, speedup={speedup_text}"
        )

    if need_mbq:
        def run_mbq_qig():
            q, scale, row_sum = affine_per_token_quantize(x)
            return cutlass_affine_w8a8_gemm(
                q,
                scale,
                row_sum,
                mbq_weight,
                mbq_weight_scale,
                mbq_weight_column_sum,
            )

        def profile_mbq_qig(events):
            q, scale, row_sum = affine_per_token_quantize(x)
            record_boundary(events, 0)
            output = cutlass_affine_w8a8_gemm(
                q,
                scale,
                row_sum,
                mbq_weight,
                mbq_weight_scale,
                mbq_weight_column_sum,
            )
            record_boundary(events, 1)
            return output

        quant_ms = elapsed_ms(lambda: affine_per_token_quantize(x), warmup, iters)
        gemm_ms = elapsed_ms(
            lambda: cutlass_affine_w8a8_gemm(
                mbq_q,
                mbq_activation_scale,
                mbq_row_sum,
                mbq_weight,
                mbq_weight_scale,
                mbq_weight_column_sum,
            ),
            warmup,
            iters,
        )
        dequant_ms = 0.0
        e2e_ms = elapsed_ms(run_mbq_qig, warmup, iters)
        timeline = profile_cuda_stages(
            profile_mbq_qig, ("quant", "gemm"), warmup, iters
        )
        breakdown = scale_breakdown_to_e2e(
            timeline,
            e2e_ms,
            ("transform", "quant", "gemm", "dequant", "output"),
        )
        stage_sum = quant_ms + gemm_ms + dequant_ms
        speedup = bf16_ms / e2e_ms if bf16_ms is not None else None
        result.update(
            mbq_qig_dynamic_quant_ms=quant_ms,
            mbq_qig_gemm_ms=gemm_ms,
            mbq_qig_dequant_ms=dequant_ms,
            mbq_qig_gemm_dequant_ms=gemm_ms + dequant_ms,
            mbq_qig_stage_sum_ms=stage_sum,
            mbq_qig_e2e_ms=e2e_ms,
            mbq_qig_e2e_tops=operations / (e2e_ms * 1.0e9),
            mbq_qig_speedup_vs_bf16=speedup,
            mbq_qig_profiled_e2e_ms=timeline["profiled_total"],
            mbq_qig_breakdown_transform_ms=breakdown["transform"],
            mbq_qig_breakdown_quant_ms=breakdown["quant"],
            mbq_qig_breakdown_gemm_ms=breakdown["gemm"],
            mbq_qig_breakdown_dequant_ms=breakdown["dequant"],
            mbq_qig_breakdown_output_ms=breakdown["output"],
        )
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  MBQ/QIG W8A8  : dynamic_quant={quant_ms:8.4f} ms, "
            f"fused_gemm_epi={gemm_ms:8.4f} ms, "
            f"stage_sum={stage_sum:8.4f} ms, "
            f"e2e={e2e_ms:8.4f} ms, speedup={speedup_text}"
        )

    if need_mas:
        def smooth_mas_slices():
            return tuple(
                smooth_slice(value, smooth_scales[index])
                for index, value in zip(mas_active, mas_input_slices)
            )

        def quantize_mas_branches():
            return tuple(affine_per_token_quantize(v) for v in mas_branches)

        def gemm_mas_branches():
            return tuple(
                cutlass_affine_w8a8_gemm(q, s, rs, w, ws, cs)
                for (q, s, rs), (w, ws, cs) in zip(
                    mas_quantized, mas_active_weights
                )
            )

        def run_masquant():
            branches = smooth_mas_slices()
            quantized = tuple(affine_per_token_quantize(v) for v in branches)
            outputs = tuple(
                cutlass_affine_w8a8_gemm(q, s, rs, w, ws, cs)
                for (q, s, rs), (w, ws, cs) in zip(
                    quantized, mas_active_weights
                )
            )
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

        def profile_masquant(events):
            branches = smooth_mas_slices()
            record_boundary(events, 0)
            quantized = tuple(affine_per_token_quantize(v) for v in branches)
            record_boundary(events, 1)
            outputs = tuple(
                cutlass_affine_w8a8_gemm(q, s, rs, w, ws, cs)
                for (q, s, rs), (w, ws, cs) in zip(
                    quantized, mas_active_weights
                )
            )
            record_boundary(events, 2)
            if len(outputs) == 1:
                return outputs[0]
            output = torch.cat(outputs, dim=0)
            record_boundary(events, 3)
            return output

        slice_smooth_ms = elapsed_ms(smooth_mas_slices, warmup, iters)
        quant_ms = elapsed_ms(quantize_mas_branches, warmup, iters)
        gemm_ms = elapsed_ms(gemm_mas_branches, warmup, iters)
        dequant_ms = 0.0
        concat_ms = (
            elapsed_ms(lambda: torch.cat(mas_outputs, dim=0), warmup, iters)
            if len(mas_outputs) > 1
            else 0.0
        )
        e2e_ms = elapsed_ms(run_masquant, warmup, iters)
        mas_profile_names = (
            ("transform", "quant", "gemm")
            if len(mas_outputs) == 1
            else ("transform", "quant", "gemm", "output")
        )
        timeline = profile_cuda_stages(
            profile_masquant,
            mas_profile_names,
            warmup,
            iters,
        )
        breakdown = scale_breakdown_to_e2e(
            timeline,
            e2e_ms,
            ("transform", "quant", "gemm", "dequant", "output"),
        )
        stage_sum = slice_smooth_ms + quant_ms + gemm_ms + dequant_ms + concat_ms
        speedup = bf16_ms / e2e_ms if bf16_ms is not None else None
        result.update(
            masquant_mode="compact_contiguous_slices",
            masquant_token_sizes=":".join(str(size) for size in mas_sizes),
            masquant_active_branches=len(mas_active),
            masquant_slice_smooth_ms=slice_smooth_ms,
            masquant_affine_quant_ms=quant_ms,
            masquant_gemm_ms=gemm_ms,
            masquant_dequant_ms=dequant_ms,
            masquant_gemm_dequant_ms=gemm_ms + dequant_ms,
            masquant_output_concat_ms=concat_ms,
            masquant_stage_sum_ms=stage_sum,
            masquant_e2e_ms=e2e_ms,
            masquant_useful_e2e_tops=operations / (e2e_ms * 1.0e9),
            masquant_executed_gemm_tops=operations / (gemm_ms * 1.0e9),
            masquant_speedup_vs_bf16=speedup,
            masquant_profiled_e2e_ms=timeline["profiled_total"],
            masquant_breakdown_transform_ms=breakdown["transform"],
            masquant_breakdown_quant_ms=breakdown["quant"],
            masquant_breakdown_gemm_ms=breakdown["gemm"],
            masquant_breakdown_dequant_ms=breakdown["dequant"],
            masquant_breakdown_output_ms=breakdown["output"],
        )
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  MASQuant W8A8 : slices={mas_sizes}, "
            f"smooth={slice_smooth_ms:8.4f} ms, quant={quant_ms:8.4f} ms, "
            f"fused_gemm_epi={gemm_ms:8.4f} ms, "
            f"concat={concat_ms:8.4f} ms, stage_sum={stage_sum:8.4f} ms, "
            f"e2e={e2e_ms:8.4f} ms, speedup={speedup_text}"
        )

    if need_mas_cmc:
        def cmc_down_branches(branches=mas_branches):
            return {
                modality: torch.mm(
                    branches[mas_active_positions[modality]],
                    mas_cmc_factors[modality][0],
                )
                for modality in mas_active_cmc
            }

        def cmc_up_branches(hidden=mas_cmc_hidden):
            return {
                modality: torch.mm(hidden[modality], mas_cmc_factors[modality][1])
                for modality in mas_active_cmc
            }

        def cmc_add_branches(outputs=mas_outputs, corrections=mas_cmc_corrections):
            return tuple(
                torch.add(outputs[position], corrections[modality])
                if modality in corrections
                else outputs[position]
                for position, modality in enumerate(mas_active)
            )

        def cmc_mas_branches(branches=mas_branches, outputs=mas_outputs):
            adjusted = list(outputs)
            for modality in mas_active_cmc:
                position = mas_active_positions[modality]
                l1, l2 = mas_cmc_factors[modality]
                adjusted[position] = cmc_compensate(
                    branches[position], adjusted[position], l1, l2
                )
            return tuple(adjusted)

        def run_masquant_cmc():
            branches = smooth_mas_slices()
            quantized = tuple(affine_per_token_quantize(v) for v in branches)
            outputs = tuple(
                cutlass_affine_w8a8_gemm(q, s, rs, w, ws, cs)
                for (q, s, rs), (w, ws, cs) in zip(
                    quantized, mas_active_weights
                )
            )
            adjusted = cmc_mas_branches(branches, outputs)
            return adjusted[0] if len(adjusted) == 1 else torch.cat(adjusted, dim=0)

        def profile_masquant_cmc(events):
            branches = smooth_mas_slices()
            record_boundary(events, 0)
            quantized = tuple(affine_per_token_quantize(v) for v in branches)
            record_boundary(events, 1)
            outputs = tuple(
                cutlass_affine_w8a8_gemm(q, s, rs, w, ws, cs)
                for (q, s, rs), (w, ws, cs) in zip(
                    quantized, mas_active_weights
                )
            )
            record_boundary(events, 2)
            adjusted = cmc_mas_branches(branches, outputs)
            if mas_active_cmc:
                record_boundary(events, 3)
            if len(adjusted) == 1:
                return adjusted[0]
            output = torch.cat(adjusted, dim=0)
            record_boundary(events, 4 if mas_active_cmc else 3)
            return output

        if mas_active_cmc:
            cmc_down_ms = elapsed_ms(cmc_down_branches, warmup, iters)
            cmc_up_ms = elapsed_ms(cmc_up_branches, warmup, iters)
            cmc_add_ms = elapsed_ms(cmc_add_branches, warmup, iters)
            cmc_isolated_ms = elapsed_ms(cmc_mas_branches, warmup, iters)
        else:
            cmc_down_ms = cmc_up_ms = cmc_add_ms = cmc_isolated_ms = 0.0
        paired_base_e2e_ms, cmc_e2e_ms, paired_base_mad_ms, cmc_e2e_mad_ms = (
            paired_elapsed_ms(
                run_masquant,
                run_masquant_cmc,
                warmup,
                iters,
                cmc_pair_repeats,
            )
        )
        if not mas_active_cmc:
            # The runtime dispatch is exactly the base path for text-only
            # decode. Report exact equality instead of independent timer noise.
            cmc_e2e_ms = paired_base_e2e_ms
            cmc_e2e_mad_ms = paired_base_mad_ms
        # Replace the earlier standalone MASQuant E2E with the fair paired
        # median, and preserve its same-timeline stage proportions.
        standalone_base_e2e_ms = float(result["masquant_e2e_ms"])
        base_rescale = paired_base_e2e_ms / standalone_base_e2e_ms
        for stage in ("transform", "quant", "gemm", "dequant", "output"):
            key = f"masquant_breakdown_{stage}_ms"
            result[key] = float(result[key]) * base_rescale
        e2e_ms = paired_base_e2e_ms
        result.update(
            masquant_e2e_ms=e2e_ms,
            masquant_useful_e2e_tops=operations / (e2e_ms * 1.0e9),
            masquant_speedup_vs_bf16=(
                bf16_ms / e2e_ms if bf16_ms is not None else None
            ),
            masquant_cmc_pair_repeats=cmc_pair_repeats,
            masquant_paired_e2e_mad_ms=paired_base_mad_ms,
        )
        cmc_profile_names = ["transform", "quant", "gemm"]
        if mas_active_cmc:
            cmc_profile_names.append("cmc")
        if len(mas_outputs) > 1:
            cmc_profile_names.append("output")
        cmc_timeline = profile_cuda_stages(
            profile_masquant_cmc, tuple(cmc_profile_names), warmup, iters
        )
        cmc_breakdown = scale_breakdown_to_e2e(
            cmc_timeline,
            cmc_e2e_ms,
            ("transform", "quant", "gemm", "dequant", "cmc", "output"),
        )
        base_e2e_for_overhead = paired_base_e2e_ms
        cmc_overhead_ms = cmc_e2e_ms - base_e2e_for_overhead
        cmc_nontext_tokens = mas_sizes[1] + mas_sizes[2]
        cmc_gemm_operations = (
            2.0 * cmc_nontext_tokens * mas_cmc_rank * (shape.k + shape.n)
        )
        cmc_speedup = bf16_ms / cmc_e2e_ms if bf16_ms is not None else None
        result.update(
            masquant_cmc_mode="compact_contiguous_slices_runtime_only",
            masquant_cmc_target_rank_ratio=cmc_rank_ratio,
            masquant_cmc_rank_alignment=cmc_rank_alignment,
            masquant_cmc_rank=mas_cmc_rank,
            masquant_cmc_effective_rank_ratio=mas_cmc_rank / min(shape.k, shape.n),
            masquant_cmc_vision_tokens=mas_sizes[1],
            masquant_cmc_audio_tokens=mas_sizes[2],
            masquant_cmc_active_branches=len(mas_active_cmc),
            masquant_cmc_down_gemm_ms=cmc_down_ms,
            masquant_cmc_up_gemm_ms=cmc_up_ms,
            masquant_cmc_add_ms=cmc_add_ms,
            masquant_cmc_isolated_ms=cmc_isolated_ms,
            masquant_cmc_base_e2e_ms=base_e2e_for_overhead,
            masquant_cmc_e2e_ms=cmc_e2e_ms,
            masquant_cmc_e2e_mad_ms=cmc_e2e_mad_ms,
            masquant_cmc_overhead_ms=cmc_overhead_ms,
            masquant_cmc_overhead_pct=(
                100.0 * cmc_overhead_ms / base_e2e_for_overhead
                if base_e2e_for_overhead
                else 0.0
            ),
            masquant_cmc_inversion_detected=(
                int(bool(mas_active_cmc) and cmc_e2e_ms < base_e2e_for_overhead)
            ),
            masquant_cmc_theoretical_extra_gemm_pct=(
                100.0 * cmc_gemm_operations / operations
            ),
            masquant_cmc_speedup_vs_bf16=cmc_speedup,
            masquant_cmc_profiled_e2e_ms=cmc_timeline["profiled_total"],
            masquant_cmc_breakdown_transform_ms=cmc_breakdown["transform"],
            masquant_cmc_breakdown_quant_ms=cmc_breakdown["quant"],
            masquant_cmc_breakdown_gemm_ms=cmc_breakdown["gemm"],
            masquant_cmc_breakdown_dequant_ms=cmc_breakdown["dequant"],
            masquant_cmc_breakdown_cmc_ms=cmc_breakdown["cmc"],
            masquant_cmc_breakdown_output_ms=cmc_breakdown["output"],
            masquant_cmc_gemm_ms=cmc_breakdown["gemm"],
        )
        speedup_text = f"{cmc_speedup:6.3f}x" if cmc_speedup is not None else "n/a"
        overhead_pct = 100.0 * cmc_overhead_ms / base_e2e_for_overhead
        print(
            f"  MASQuant + CMC: rank={mas_cmc_rank}, nontext={cmc_nontext_tokens}, "
            f"cmc={cmc_isolated_ms:8.4f} ms, base={base_e2e_for_overhead:8.4f} ms, "
            f"e2e={cmc_e2e_ms:8.4f} ms, overhead={cmc_overhead_ms:8.4f} ms "
            f"({overhead_pct:6.2f}%), speedup={speedup_text}"
        )

    if need_mquant:
        def pad_mquant_input():
            if not mquant_had_config or mquant_had_config.effective_k == shape.k:
                return x
            return torch_functional.pad(
                x, (0, mquant_had_config.effective_k - shape.k)
            )

        def transform_mquant_input():
            value = pad_mquant_input()
            if mquant_had_config:
                value = hadamard_mix(
                    hadamard_power2(value, mquant_had_config.groups),
                    mquant_had_small,
                )
            return value

        def run_mquant():
            value = transform_mquant_input()
            q, row_sum = static_affine_quantize(value, mquant_activation_scale)
            return cutlass_affine_w8a8_gemm(
                q,
                mquant_activation_row_scale,
                row_sum,
                mquant_weight,
                mquant_weight_scale,
                mquant_weight_column_sum,
            )

        if mquant_had_config:
            def profile_mquant(events):
                value = transform_mquant_input()
                record_boundary(events, 0)
                q, row_sum = static_affine_quantize(value, mquant_activation_scale)
                record_boundary(events, 1)
                output = cutlass_affine_w8a8_gemm(
                    q,
                    mquant_activation_row_scale,
                    row_sum,
                    mquant_weight,
                    mquant_weight_scale,
                    mquant_weight_column_sum,
                )
                record_boundary(events, 2)
                return output

            mquant_profile_names = ("transform", "quant", "gemm")
        else:
            def profile_mquant(events):
                q, row_sum = static_affine_quantize(x, mquant_activation_scale)
                record_boundary(events, 0)
                output = cutlass_affine_w8a8_gemm(
                    q,
                    mquant_activation_row_scale,
                    row_sum,
                    mquant_weight,
                    mquant_weight_scale,
                    mquant_weight_column_sum,
                )
                record_boundary(events, 1)
                return output

            mquant_profile_names = ("quant", "gemm")

        had_pad_ms = 0.0
        had_power2_ms = 0.0
        had_mix_ms = 0.0
        if mquant_had_config:
            if mquant_had_config.effective_k != shape.k:
                had_pad_ms = elapsed_ms(pad_mquant_input, warmup, iters)
            had_power2_ms = elapsed_ms(
                lambda: hadamard_power2(
                    mquant_padded_input, mquant_had_config.groups
                ),
                warmup,
                iters,
            )
            had_mix_ms = elapsed_ms(
                lambda: hadamard_mix(mquant_h_power2, mquant_had_small),
                warmup,
                iters,
            )
        static_quant_ms = elapsed_ms(
            lambda: static_affine_quantize(mquant_input, mquant_activation_scale),
            warmup,
            iters,
        )
        gemm_ms = elapsed_ms(
            lambda: cutlass_affine_w8a8_gemm(
                mquant_q,
                mquant_activation_row_scale,
                mquant_row_sum,
                mquant_weight,
                mquant_weight_scale,
                mquant_weight_column_sum,
            ),
            warmup,
            iters,
        )
        dequant_ms = 0.0
        e2e_ms = elapsed_ms(run_mquant, warmup, iters)
        timeline = profile_cuda_stages(
            profile_mquant, mquant_profile_names, warmup, iters
        )
        breakdown = scale_breakdown_to_e2e(
            timeline,
            e2e_ms,
            ("transform", "quant", "gemm", "dequant", "output"),
        )
        had_total_ms = had_pad_ms + had_power2_ms + had_mix_ms
        stage_sum = had_total_ms + static_quant_ms + gemm_ms + dequant_ms
        speedup = bf16_ms / e2e_ms if bf16_ms is not None else None
        result.update(
            mquant_hadamard_original_k=shape.k,
            mquant_hadamard_effective_k=(
                mquant_had_config.effective_k if mquant_had_config else shape.k
            ),
            mquant_hadamard_groups=(
                mquant_had_config.groups if mquant_had_config else 0
            ),
            mquant_hadamard_power2_size=(
                mquant_had_config.power2_size if mquant_had_config else 0
            ),
            mquant_hadamard_1024_ms=had_power2_ms,
            mquant_hadamard_mix12_ms=had_mix_ms,
            mquant_hadamard_pad_ms=had_pad_ms,
            mquant_hadamard_power2_ms=had_power2_ms,
            mquant_hadamard_mix_ms=had_mix_ms,
            mquant_hadamard_total_ms=had_total_ms,
            mquant_static_quant_ms=static_quant_ms,
            mquant_gemm_ms=gemm_ms,
            mquant_dequant_ms=dequant_ms,
            mquant_gemm_dequant_ms=gemm_ms + dequant_ms,
            mquant_stage_sum_ms=stage_sum,
            mquant_e2e_ms=e2e_ms,
            mquant_e2e_tops=operations / (e2e_ms * 1.0e9),
            mquant_speedup_vs_bf16=speedup,
            mquant_profiled_e2e_ms=timeline["profiled_total"],
            mquant_breakdown_transform_ms=breakdown["transform"],
            mquant_breakdown_quant_ms=breakdown["quant"],
            mquant_breakdown_gemm_ms=breakdown["gemm"],
            mquant_breakdown_dequant_ms=breakdown["dequant"],
            mquant_breakdown_output_ms=breakdown["output"],
        )
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  MQuant W8A8   : had_pad={had_pad_ms:8.4f} ms, "
            f"had_power2={had_power2_ms:8.4f} ms, "
            f"had_mix={had_mix_ms:8.4f} ms, static_quant={static_quant_ms:8.4f} ms, "
            f"fused_gemm_epi={gemm_ms:8.4f} ms, "
            f"stage_sum={stage_sum:8.4f} ms, "
            f"e2e={e2e_ms:8.4f} ms, speedup={speedup_text}"
        )

    if "triton_w4a8" in targets:
        quant_ms = elapsed_ms(lambda: quantize_activation_w4(x), warmup, iters)
        gemm_ms = elapsed_ms(
            lambda: w4a8_gemm(
                q_w4,
                token_scale_w4,
                packed_weight_w4,
                weight_scale_w4,
                group_size=group_size,
                output_dtype=torch.bfloat16,
            ),
            warmup,
            iters,
        )
        total_ms = quant_ms + gemm_ms
        gemm_tops = operations / (gemm_ms * 1.0e9)
        total_tops = operations / (total_ms * 1.0e9)
        speedup = bf16_ms / total_ms if bf16_ms is not None else None
        result.update(
            triton_w4a8_quant_ms=quant_ms,
            triton_w4a8_gemm_ms=gemm_ms,
            triton_w4a8_total_ms=total_ms,
            triton_w4a8_gemm_tops=gemm_tops,
            triton_w4a8_total_tops=total_tops,
            triton_w4a8_speedup_vs_bf16=speedup,
        )
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  Triton W4A8   : quant={quant_ms:8.4f} ms, gemm={gemm_ms:8.4f} ms, "
            f"total={total_ms:8.4f} ms, GEMM TOPS={gemm_tops:8.2f}, "
            f"E2E TOPS={total_tops:8.2f}, speedup={speedup_text}"
        )

    if "triton_w8a8" in targets:
        gemm_ms = elapsed_ms(
            lambda: w8a8_gemm(
                q_w8,
                token_scale_w8,
                quantized_weight_w8,
                weight_scale_w8,
                output_dtype=torch.bfloat16,
            ),
            warmup,
            iters,
        )
        total_ms = triton_w8_quant_ms + gemm_ms
        gemm_tops = operations / (gemm_ms * 1.0e9)
        total_tops = operations / (total_ms * 1.0e9)
        speedup = bf16_ms / total_ms if bf16_ms is not None else None
        result.update(
            triton_w8a8_quant_ms=triton_w8_quant_ms,
            triton_w8a8_gemm_ms=gemm_ms,
            triton_w8a8_total_ms=total_ms,
            triton_w8a8_gemm_tops=gemm_tops,
            triton_w8a8_total_tops=total_tops,
            triton_w8a8_speedup_vs_bf16=speedup,
        )
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  Triton W8A8   : quant={triton_w8_quant_ms:8.4f} ms, gemm={gemm_ms:8.4f} ms, "
            f"total={total_ms:8.4f} ms, GEMM TOPS={gemm_tops:8.2f}, "
            f"E2E TOPS={total_tops:8.2f}, speedup={speedup_text}"
        )

    gc.collect()
    torch.cuda.empty_cache()
    return result


def write_csv(results: list[dict[str, object]], output_path: str) -> Path:
    """Write all benchmark records to one CSV file and return its path."""
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in results for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    return path.resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m", type=int, nargs="+", default=[1, 16, 128, 512, 711, 4096]
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=TARGETS,
        default=["bf16", "mbq_qig", "masquant", "masquant_cmc", "mquant"],
        help="benchmark targets (default includes MASQuant with and without CMC)",
    )
    parser.add_argument(
        "--layer",
        choices=["all", *ALL_LINEAR_SHAPES],
        default="all",
        help=(
            "layer shape; model-specific keys such as qkv4b/down8b/gateup32b "
            "select Qwen3-VL fused Linear operators"
        ),
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--cmc-rank-ratio", type=float, default=0.02)
    parser.add_argument("--cmc-rank-alignment", type=int, default=16)
    parser.add_argument(
        "--cmc-pair-repeats",
        type=int,
        default=7,
        help="alternating AB/BA repeats for MASQuant vs CMC E2E",
    )
    parser.add_argument(
        "--cooldown-ms",
        type=float,
        default=100.0,
        help="GPU idle interval before every measured object",
    )
    parser.add_argument(
        "--min-warmup-ms",
        type=float,
        default=100.0,
        help="minimum synchronized GPU warmup duration after cooldown",
    )
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1095)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=1512)
    parser.add_argument("--clock-tolerance-mhz", type=int, default=15)
    parser.add_argument(
        "--reference-sm-clock-mhz",
        type=int,
        default=1410,
        help="SM clock corresponding to the reference dense peak rates",
    )
    parser.add_argument(
        "--reference-bf16-peak-tflops",
        type=float,
        default=312.0,
        help="dense BF16 Tensor Core peak at --reference-sm-clock-mhz",
    )
    parser.add_argument(
        "--reference-int8-peak-tops",
        type=float,
        default=624.0,
        help="dense INT8 Tensor Core peak at --reference-sm-clock-mhz",
    )
    parser.add_argument(
        "--skip-clock-check",
        action="store_true",
        help="do not validate nvidia-smi clocks before and after the run",
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="CSV output path; keep generated data outside the source package",
    )
    return parser.parse_args()


def main() -> None:
    global BENCHMARK_COOLDOWN_SECONDS, BENCHMARK_MIN_WARMUP_SECONDS
    global BENCHMARK_SM_CLOCK_MHZ, BENCHMARK_MEMORY_CLOCK_MHZ
    global REFERENCE_SM_CLOCK_MHZ, REFERENCE_BF16_PEAK_TFLOPS
    global REFERENCE_INT8_PEAK_TOPS
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires an NVIDIA CUDA GPU")
    _load_operator_backends()
    if any(m <= 0 for m in args.m):
        raise ValueError("all M values must be positive")
    if len(set(args.targets)) != len(args.targets):
        raise ValueError("--targets must not contain duplicates")
    if not 0.0 < args.cmc_rank_ratio <= 1.0:
        raise ValueError("--cmc-rank-ratio must be in (0, 1]")
    if args.cmc_rank_alignment <= 0:
        raise ValueError("--cmc-rank-alignment must be positive")
    if args.cmc_pair_repeats <= 0:
        raise ValueError("--cmc-pair-repeats must be positive")
    if args.cooldown_ms < 0:
        raise ValueError("--cooldown-ms must be non-negative")
    if args.min_warmup_ms < 0:
        raise ValueError("--min-warmup-ms must be non-negative")
    if args.clock_tolerance_mhz < 0:
        raise ValueError("--clock-tolerance-mhz must be non-negative")
    if args.reference_sm_clock_mhz <= 0:
        raise ValueError("--reference-sm-clock-mhz must be positive")
    if args.reference_bf16_peak_tflops <= 0 or args.reference_int8_peak_tops <= 0:
        raise ValueError("reference peak rates must be positive")
    BENCHMARK_COOLDOWN_SECONDS = args.cooldown_ms / 1000.0
    BENCHMARK_MIN_WARMUP_SECONDS = args.min_warmup_ms / 1000.0

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    BENCHMARK_SM_CLOCK_MHZ = args.expected_sm_clock_mhz
    BENCHMARK_MEMORY_CLOCK_MHZ = args.expected_memory_clock_mhz
    REFERENCE_SM_CLOCK_MHZ = args.reference_sm_clock_mhz
    REFERENCE_BF16_PEAK_TFLOPS = args.reference_bf16_peak_tflops
    REFERENCE_INT8_PEAK_TOPS = args.reference_int8_peak_tops
    if not args.skip_clock_check:
        start_sm, start_memory = validate_gpu_clocks(
            device_index,
            args.expected_sm_clock_mhz,
            args.expected_memory_clock_mhz,
            args.clock_tolerance_mhz,
        )
        print(f"Validated locked clocks: SM={start_sm} MHz, memory={start_memory} MHz")
    torch.manual_seed(args.seed)
    gpu_name = torch.cuda.get_device_name(device)
    if args.layer == "all":
        selected = LAYERS.values()
    else:
        selected = [ALL_LINEAR_SHAPES[args.layer]]

    targets = tuple(args.targets)
    print(
        f"GPU: {gpu_name}; targets={','.join(targets)}; group_size={args.group_size}; "
        f"warmup={args.warmup}; iters={args.iters}; seed={args.seed}; "
        f"cooldown={args.cooldown_ms:g} ms; min warmup={args.min_warmup_ms:g} ms; "
        f"CMC pair repeats={args.cmc_pair_repeats}"
    )
    print("Per-token quantization means one activation scale for each of the M rows.\n")
    results: list[dict[str, object]] = []
    for shape in selected:
        for m in args.m:
            result = benchmark_shape(
                shape,
                m,
                args.group_size,
                args.warmup,
                args.iters,
                device,
                targets,
                args.cmc_rank_ratio,
                args.cmc_rank_alignment,
                args.cmc_pair_repeats,
            )
            result["gpu"] = gpu_name
            result["device"] = str(device)
            result["seed"] = args.seed
            results.append(result)

    if not args.skip_clock_check:
        end_sm, end_memory = validate_gpu_clocks(
            device_index,
            args.expected_sm_clock_mhz,
            args.expected_memory_clock_mhz,
            args.clock_tolerance_mhz,
        )
        print(f"End clocks: SM={end_sm} MHz, memory={end_memory} MHz")
    csv_path = write_csv(results, args.csv)
    print(f"\nCSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
