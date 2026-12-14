"""Algorithm-level MBQ/QIG, MASQuant and MQuant paths using QQQ W4A8 GEMM.

This module deliberately owns all QQQ-specific preparation and measurements so
``benchmark_all.py`` only dispatches targets and merges returned CSV fields.
Weight generation/INT4 packing/workspace allocation are offline and untimed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as torch_functional
from torch import Tensor

from deployment.operator.algorithm_kernels import (
    aligned_cmc_rank,
    cmc_compensate,
    make_hadamard_matrix,
    modality_sizes,
    smooth_slice,
    static_affine_canonical_quantize,
)
from deployment.operator.cutlass_w8a8 import hadamard_mix, hadamard_power2

from .backend import (
    QQQWorkspace,
    allocate_qqq_workspace,
    pack_qqq_affine_int4,
    quantize_affine_activation,
    w4a8_qqq_affine_gemm,
)


TARGETS = (
    "mbq_qig_w4a8_qqq",
    "masquant_w4a8_qqq",
    "masquant_cmc_w4a8_qqq",
    "mquant_w4a8_qqq",
)
ALL_STAGES = ("transform", "quant", "gemm", "dequant", "output")


@dataclass
class PackedQQQWeight:
    packed: Tensor
    scale: Tensor
    workspace: QQQWorkspace


def _random_packed_weight(n: int, k: int, device: torch.device) -> PackedQQQWeight:
    """Create synthetic centered-affine UINT4 data and pack it offline."""
    quantized_u4 = torch.randint(0, 15, (n, k), device=device, dtype=torch.uint8)
    scale = torch.empty((n, 1), device=device, dtype=torch.float32).uniform_(
        5.0e-4, 2.0e-3
    )
    packed, packed_scale = pack_qqq_affine_int4(
        quantized_u4, scale, zero_point=7
    )
    return PackedQQQWeight(
        packed=packed,
        scale=packed_scale,
        workspace=allocate_qqq_workspace(packed),
    )


def _gemm(q: Tensor, scale: Tensor, weight: PackedQQQWeight) -> Tensor:
    return w4a8_qqq_affine_gemm(
        q,
        scale.float(),
        weight.packed,
        weight.scale,
        output_dtype=torch.bfloat16,
        workspace=weight.workspace,
    )


def _put_breakdown(
    result: dict[str, object], prefix: str, breakdown: dict[str, float]
) -> None:
    for stage in ALL_STAGES:
        result[f"{prefix}_breakdown_{stage}_ms"] = breakdown[stage]


@torch.inference_mode()
def benchmark_qqq_algorithms(
    *,
    x: Tensor,
    layer_name: str,
    n: int,
    bf16_ms: Optional[float],
    targets: tuple[str, ...],
    warmup: int,
    iters: int,
    elapsed_ms: Callable,
    paired_elapsed_ms: Callable,
    profile_cuda_stages: Callable,
    scale_breakdown_to_e2e: Callable,
    record_boundary: Callable,
    cmc_rank_ratio: float,
    cmc_rank_alignment: int,
    cmc_pair_repeats: int,
    mquant_hadamard_config=None,
) -> dict[str, object]:
    """Benchmark requested QQQ targets and return fields for one CSV row."""
    requested = set(targets) & set(TARGETS)
    if not requested:
        return {}
    m, k = x.shape
    operations = 2.0 * m * n * k
    result: dict[str, object] = {
        "w4a8_qqq_backend": "official_per_channel_bf16_epilogue",
        "w4a8_qqq_weight_scheme": "centered_affine_uint4_zp7_canonical_signed",
        "w4a8_qqq_activation_scheme": "centered_affine_uint8_zp127_canonical_signed",
        "w4a8_qqq_fused_dequant": 1,
    }

    if "mbq_qig_w4a8_qqq" in requested:
        prefix = "mbq_qig_w4a8_qqq"
        weight = _random_packed_weight(n, k, x.device)
        prepared_q, prepared_scale = quantize_affine_activation(x)
        _gemm(prepared_q, prepared_scale, weight)  # compile/warm extension

        def quantize():
            return quantize_affine_activation(x)

        def gemm():
            return _gemm(prepared_q, prepared_scale, weight)

        def run(events=None):
            q, scale = quantize_affine_activation(x)
            record_boundary(events, 0)
            output = _gemm(q, scale, weight)
            record_boundary(events, 1)
            return output

        quant_ms = elapsed_ms(quantize, warmup, iters)
        gemm_ms = elapsed_ms(gemm, warmup, iters)
        e2e_ms = elapsed_ms(lambda: run(None), warmup, iters)
        timeline = profile_cuda_stages(run, ("quant", "gemm"), warmup, iters)
        breakdown = scale_breakdown_to_e2e(timeline, e2e_ms, ALL_STAGES)
        speedup = bf16_ms / e2e_ms if bf16_ms is not None else None
        result.update(
            {
                f"{prefix}_dynamic_quant_ms": quant_ms,
                f"{prefix}_gemm_ms": gemm_ms,
                f"{prefix}_dequant_ms": 0.0,
                f"{prefix}_stage_sum_ms": quant_ms + gemm_ms,
                f"{prefix}_e2e_ms": e2e_ms,
                f"{prefix}_e2e_tops": operations / (e2e_ms * 1.0e9),
                f"{prefix}_speedup_vs_bf16": speedup,
                f"{prefix}_profiled_e2e_ms": timeline["profiled_total"],
            }
        )
        _put_breakdown(result, prefix, breakdown)
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  MBQ/QIG QQQ W4A8: quant={quant_ms:8.4f} ms, "
            f"gemm+epi={gemm_ms:8.4f} ms, e2e={e2e_ms:8.4f} ms, "
            f"speedup={speedup_text}"
        )

    need_mas = bool(
        {"masquant_w4a8_qqq", "masquant_cmc_w4a8_qqq"} & requested
    )
    need_mas_cmc = "masquant_cmc_w4a8_qqq" in requested
    if need_mas:
        prefix = "masquant_w4a8_qqq"
        sizes = modality_sizes(m)
        offsets = (0, sizes[0], sizes[0] + sizes[1], m)
        active = tuple(index for index, size in enumerate(sizes) if size)
        active_positions = {modality: index for index, modality in enumerate(active)}
        input_slices = tuple(x[offsets[index] : offsets[index + 1]] for index in active)
        smooth_scales = torch.empty(
            (3, k), device=x.device, dtype=torch.float32
        ).uniform_(0.5, 2.0).to(torch.bfloat16)
        weights = tuple(_random_packed_weight(n, k, x.device) for _ in active)

        def smooth():
            return tuple(
                smooth_slice(value, smooth_scales[index])
                for index, value in zip(active, input_slices)
            )

        prepared_branches = smooth()
        prepared_quantized = tuple(
            quantize_affine_activation(value) for value in prepared_branches
        )

        def quantize():
            return tuple(
                quantize_affine_activation(value) for value in prepared_branches
            )

        def gemm():
            return tuple(
                _gemm(q, scale, weight)
                for (q, scale), weight in zip(prepared_quantized, weights)
            )

        prepared_outputs = gemm()

        if need_mas_cmc:
            cmc_rank = aligned_cmc_rank(k, n, cmc_rank_ratio, cmc_rank_alignment)
            active_cmc = tuple(index for index in active if index != 0)
            cmc_factors = {
                modality: (
                    torch.randn(
                        (k, cmc_rank), device=x.device, dtype=torch.bfloat16
                    )
                    / k**0.5,
                    torch.randn(
                        (cmc_rank, n), device=x.device, dtype=torch.bfloat16
                    )
                    / cmc_rank**0.5,
                )
                for modality in active_cmc
            }

        def merge():
            return (
                prepared_outputs[0]
                if len(prepared_outputs) == 1
                else torch.cat(prepared_outputs, dim=0)
            )

        def run(events=None):
            branches = smooth()
            record_boundary(events, 0)
            quantized = tuple(
                quantize_affine_activation(value) for value in branches
            )
            record_boundary(events, 1)
            outputs = tuple(
                _gemm(q, scale, weight)
                for (q, scale), weight in zip(quantized, weights)
            )
            record_boundary(events, 2)
            if len(outputs) == 1:
                return outputs[0]
            output = torch.cat(outputs, dim=0)
            record_boundary(events, 3)
            return output

        smooth_ms = elapsed_ms(smooth, warmup, iters)
        quant_ms = elapsed_ms(quantize, warmup, iters)
        gemm_ms = elapsed_ms(gemm, warmup, iters)
        output_ms = elapsed_ms(merge, warmup, iters) if len(active) > 1 else 0.0
        e2e_ms = elapsed_ms(lambda: run(None), warmup, iters)
        profile_names = (
            ("transform", "quant", "gemm", "output")
            if len(active) > 1
            else ("transform", "quant", "gemm")
        )
        timeline = profile_cuda_stages(run, profile_names, warmup, iters)
        breakdown = scale_breakdown_to_e2e(timeline, e2e_ms, ALL_STAGES)
        speedup = bf16_ms / e2e_ms if bf16_ms is not None else None
        result.update(
            {
                f"{prefix}_mode": "compact_contiguous_slices_affine_qqq",
                f"{prefix}_token_sizes": ":".join(str(size) for size in sizes),
                f"{prefix}_active_branches": len(active),
                f"{prefix}_slice_smooth_ms": smooth_ms,
                f"{prefix}_affine_quant_ms": quant_ms,
                f"{prefix}_gemm_ms": gemm_ms,
                f"{prefix}_dequant_ms": 0.0,
                f"{prefix}_output_concat_ms": output_ms,
                f"{prefix}_stage_sum_ms": smooth_ms + quant_ms + gemm_ms + output_ms,
                f"{prefix}_e2e_ms": e2e_ms,
                f"{prefix}_useful_e2e_tops": operations / (e2e_ms * 1.0e9),
                f"{prefix}_executed_gemm_tops": operations / (gemm_ms * 1.0e9),
                f"{prefix}_speedup_vs_bf16": speedup,
                f"{prefix}_profiled_e2e_ms": timeline["profiled_total"],
            }
        )
        _put_breakdown(result, prefix, breakdown)
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  MASQuant QQQ W4A8: slices={sizes}, smooth={smooth_ms:8.4f} ms, "
            f"quant={quant_ms:8.4f} ms, gemm+epi={gemm_ms:8.4f} ms, "
            f"concat={output_ms:8.4f} ms, e2e={e2e_ms:8.4f} ms, "
            f"speedup={speedup_text}"
        )

        if need_mas_cmc:
            cmc_prefix = "masquant_cmc_w4a8_qqq"

            def cmc_down(branches=prepared_branches):
                return {
                    modality: torch.mm(
                        branches[active_positions[modality]],
                        cmc_factors[modality][0],
                    )
                    for modality in active_cmc
                }

            prepared_cmc_hidden = cmc_down()

            def cmc_up(hidden=prepared_cmc_hidden):
                return {
                    modality: torch.mm(hidden[modality], cmc_factors[modality][1])
                    for modality in active_cmc
                }

            prepared_cmc_corrections = cmc_up()

            def cmc_add(
                outputs=prepared_outputs, corrections=prepared_cmc_corrections
            ):
                return tuple(
                    torch.add(outputs[position], corrections[modality])
                    if modality in corrections
                    else outputs[position]
                    for position, modality in enumerate(active)
                )

            def cmc_branches(branches, outputs):
                adjusted = list(outputs)
                for modality in active_cmc:
                    position = active_positions[modality]
                    l1, l2 = cmc_factors[modality]
                    adjusted[position] = cmc_compensate(
                        branches[position], adjusted[position], l1, l2
                    )
                return tuple(adjusted)

            def isolated_cmc():
                return cmc_branches(prepared_branches, prepared_outputs)

            def run_cmc(events=None):
                branches = smooth()
                record_boundary(events, 0)
                quantized = tuple(
                    quantize_affine_activation(value) for value in branches
                )
                record_boundary(events, 1)
                outputs = tuple(
                    _gemm(q, scale, weight)
                    for (q, scale), weight in zip(quantized, weights)
                )
                record_boundary(events, 2)
                adjusted = cmc_branches(branches, outputs)
                if active_cmc:
                    record_boundary(events, 3)
                if len(adjusted) == 1:
                    return adjusted[0]
                output = torch.cat(adjusted, dim=0)
                record_boundary(events, 4 if active_cmc else 3)
                return output

            cmc_down_ms = elapsed_ms(cmc_down, warmup, iters) if active_cmc else 0.0
            cmc_up_ms = elapsed_ms(cmc_up, warmup, iters) if active_cmc else 0.0
            cmc_add_ms = elapsed_ms(cmc_add, warmup, iters) if active_cmc else 0.0
            cmc_isolated_ms = (
                elapsed_ms(isolated_cmc, warmup, iters) if active_cmc else 0.0
            )
            paired_base_ms, cmc_e2e_ms, paired_base_mad_ms, cmc_e2e_mad_ms = (
                paired_elapsed_ms(
                    lambda: run(None),
                    lambda: run_cmc(None),
                    warmup,
                    iters,
                    cmc_pair_repeats,
                )
            )
            if not active_cmc:
                cmc_e2e_ms = paired_base_ms
                cmc_e2e_mad_ms = paired_base_mad_ms

            # Match W8A8's paired methodology: when CMC is requested, make the
            # adjacent MASQuant base bar the paired base and preserve its
            # same-timeline stage proportions.
            standalone_base_ms = float(result[f"{prefix}_e2e_ms"])
            base_ratio = paired_base_ms / standalone_base_ms
            for stage in ALL_STAGES:
                key = f"{prefix}_breakdown_{stage}_ms"
                result[key] = float(result[key]) * base_ratio
            result.update(
                {
                    f"{prefix}_e2e_ms": paired_base_ms,
                    f"{prefix}_useful_e2e_tops": operations
                    / (paired_base_ms * 1.0e9),
                    f"{prefix}_e2e_tops": operations / (paired_base_ms * 1.0e9),
                    f"{prefix}_speedup_vs_bf16": (
                        bf16_ms / paired_base_ms if bf16_ms is not None else None
                    ),
                    f"{prefix}_paired_e2e_mad_ms": paired_base_mad_ms,
                }
            )

            cmc_profile_names = ["transform", "quant", "gemm"]
            if active_cmc:
                cmc_profile_names.append("cmc")
            if len(active) > 1:
                cmc_profile_names.append("output")
            cmc_timeline = profile_cuda_stages(
                run_cmc, tuple(cmc_profile_names), warmup, iters
            )
            cmc_breakdown = scale_breakdown_to_e2e(
                cmc_timeline,
                cmc_e2e_ms,
                (*ALL_STAGES[:-1], "cmc", ALL_STAGES[-1]),
            )
            nontext_tokens = sizes[1] + sizes[2]
            cmc_operations = 2.0 * nontext_tokens * cmc_rank * (k + n)
            cmc_speedup = bf16_ms / cmc_e2e_ms if bf16_ms is not None else None
            result.update(
                {
                    f"{cmc_prefix}_mode": "compact_contiguous_slices_runtime_only",
                    f"{cmc_prefix}_target_rank_ratio": cmc_rank_ratio,
                    f"{cmc_prefix}_rank_alignment": cmc_rank_alignment,
                    f"{cmc_prefix}_rank": cmc_rank,
                    f"{cmc_prefix}_effective_rank_ratio": cmc_rank / min(k, n),
                    f"{cmc_prefix}_vision_tokens": sizes[1],
                    f"{cmc_prefix}_audio_tokens": sizes[2],
                    f"{cmc_prefix}_active_branches": len(active_cmc),
                    f"{cmc_prefix}_pair_repeats": cmc_pair_repeats,
                    f"{cmc_prefix}_down_gemm_ms": cmc_down_ms,
                    f"{cmc_prefix}_up_gemm_ms": cmc_up_ms,
                    f"{cmc_prefix}_add_ms": cmc_add_ms,
                    f"{cmc_prefix}_isolated_ms": cmc_isolated_ms,
                    f"{cmc_prefix}_base_e2e_ms": paired_base_ms,
                    f"{cmc_prefix}_e2e_ms": cmc_e2e_ms,
                    f"{cmc_prefix}_e2e_tops": operations / (cmc_e2e_ms * 1.0e9),
                    f"{cmc_prefix}_e2e_mad_ms": cmc_e2e_mad_ms,
                    f"{cmc_prefix}_overhead_ms": cmc_e2e_ms - paired_base_ms,
                    f"{cmc_prefix}_overhead_pct": (
                        100.0 * (cmc_e2e_ms - paired_base_ms) / paired_base_ms
                    ),
                    f"{cmc_prefix}_inversion_detected": int(
                        bool(active_cmc) and cmc_e2e_ms < paired_base_ms
                    ),
                    f"{cmc_prefix}_theoretical_extra_gemm_pct": (
                        100.0 * cmc_operations / operations
                    ),
                    f"{cmc_prefix}_speedup_vs_bf16": cmc_speedup,
                    f"{cmc_prefix}_profiled_e2e_ms": cmc_timeline[
                        "profiled_total"
                    ],
                    f"{cmc_prefix}_dequant_ms": 0.0,
                    # Main QQQ GEMM isolation is shared with adjacent MASQuant.
                    f"{cmc_prefix}_gemm_ms": gemm_ms,
                    f"{cmc_prefix}_breakdown_transform_ms": cmc_breakdown[
                        "transform"
                    ],
                    f"{cmc_prefix}_breakdown_quant_ms": cmc_breakdown["quant"],
                    f"{cmc_prefix}_breakdown_gemm_ms": cmc_breakdown["gemm"],
                    f"{cmc_prefix}_breakdown_dequant_ms": cmc_breakdown[
                        "dequant"
                    ],
                    f"{cmc_prefix}_breakdown_cmc_ms": cmc_breakdown["cmc"],
                    f"{cmc_prefix}_breakdown_output_ms": cmc_breakdown["output"],
                }
            )
            cmc_speedup_text = (
                f"{cmc_speedup:6.3f}x" if cmc_speedup is not None else "n/a"
            )
            print(
                f"  MASQuant + CMC QQQ W4A8: rank={cmc_rank}, "
                f"nontext={nontext_tokens}, cmc={cmc_isolated_ms:8.4f} ms, "
                f"base={paired_base_ms:8.4f} ms, e2e={cmc_e2e_ms:8.4f} ms, "
                f"speedup={cmc_speedup_text}"
            )

    if "mquant_w4a8_qqq" in requested:
        prefix = "mquant_w4a8_qqq"
        mquant_k = (
            mquant_hadamard_config.effective_k
            if mquant_hadamard_config
            else k
        )
        weight = _random_packed_weight(n, mquant_k, x.device)
        static_scale = torch.empty(1, device=x.device, dtype=torch.float32).uniform_(
            0.01, 0.02
        )
        # QQQ's epilogue always reads one activation scale per row. MQuant's
        # scalar is static, so a repeated [M] buffer is prepared/cached offline.
        static_row_scale = static_scale.expand(m).contiguous()
        had_small = (
            make_hadamard_matrix(mquant_hadamard_config.groups, x.device)
            if mquant_hadamard_config
            else None
        )

        def transform():
            if mquant_hadamard_config is None:
                return x
            value = (
                torch_functional.pad(
                    x, (0, mquant_hadamard_config.effective_k - k)
                )
                if mquant_hadamard_config.effective_k != k
                else x
            )
            return hadamard_mix(
                hadamard_power2(value, mquant_hadamard_config.groups),
                had_small,
            )

        prepared_input = transform()
        prepared_q = static_affine_canonical_quantize(prepared_input, static_scale)
        _gemm(prepared_q, static_row_scale, weight)

        def quantize():
            return static_affine_canonical_quantize(prepared_input, static_scale)

        def gemm():
            return _gemm(prepared_q, static_row_scale, weight)

        def run(events=None):
            value = transform()
            if mquant_hadamard_config is not None:
                record_boundary(events, 0)
                quant_boundary = 1
                gemm_boundary = 2
            else:
                quant_boundary = 0
                gemm_boundary = 1
            q = static_affine_canonical_quantize(value, static_scale)
            record_boundary(events, quant_boundary)
            output = _gemm(q, static_row_scale, weight)
            record_boundary(events, gemm_boundary)
            return output

        transform_ms = (
            elapsed_ms(transform, warmup, iters)
            if mquant_hadamard_config is not None
            else 0.0
        )
        quant_ms = elapsed_ms(quantize, warmup, iters)
        gemm_ms = elapsed_ms(gemm, warmup, iters)
        e2e_ms = elapsed_ms(lambda: run(None), warmup, iters)
        profile_names = (
            ("transform", "quant", "gemm")
            if mquant_hadamard_config is not None
            else ("quant", "gemm")
        )
        timeline = profile_cuda_stages(run, profile_names, warmup, iters)
        breakdown = scale_breakdown_to_e2e(timeline, e2e_ms, ALL_STAGES)
        speedup = bf16_ms / e2e_ms if bf16_ms is not None else None
        result.update(
            {
                f"{prefix}_hadamard_original_k": k,
                f"{prefix}_hadamard_effective_k": mquant_k,
                f"{prefix}_hadamard_groups": (
                    mquant_hadamard_config.groups
                    if mquant_hadamard_config is not None
                    else 0
                ),
                f"{prefix}_hadamard_power2_size": (
                    mquant_hadamard_config.power2_size
                    if mquant_hadamard_config is not None
                    else 0
                ),
                f"{prefix}_hadamard_total_ms": transform_ms,
                f"{prefix}_static_quant_ms": quant_ms,
                f"{prefix}_gemm_ms": gemm_ms,
                f"{prefix}_dequant_ms": 0.0,
                f"{prefix}_stage_sum_ms": transform_ms + quant_ms + gemm_ms,
                f"{prefix}_e2e_ms": e2e_ms,
                f"{prefix}_e2e_tops": operations / (e2e_ms * 1.0e9),
                f"{prefix}_speedup_vs_bf16": speedup,
                f"{prefix}_profiled_e2e_ms": timeline["profiled_total"],
            }
        )
        _put_breakdown(result, prefix, breakdown)
        speedup_text = f"{speedup:6.3f}x" if speedup is not None else "n/a"
        print(
            f"  MQuant QQQ W4A8: transform={transform_ms:8.4f} ms, "
            f"static_quant={quant_ms:8.4f} ms, gemm+epi={gemm_ms:8.4f} ms, "
            f"e2e={e2e_ms:8.4f} ms, speedup={speedup_text}"
        )

    torch.cuda.synchronize()
    return result


__all__ = ["TARGETS", "benchmark_qqq_algorithms"]
