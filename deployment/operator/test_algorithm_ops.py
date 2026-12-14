"""Numerical checks for MBQ/QIG, MASQuant and MQuant benchmark operators."""

from __future__ import annotations

# Support both repository-root module commands and direct script execution.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import hashlib
import math

import torch

from deployment.operator.algorithm_kernels import (
    aligned_cmc_rank,
    affine_per_token_quantize,
    cmc_compensate,
    make_hadamard_matrix,
    mquant_down_hadamard_config,
    modality_sizes,
    smooth_slice,
    static_affine_quantize,
    static_affine_canonical_quantize,
    static_quantize,
)
from deployment.operator.cutlass_w8a8 import (
    cutlass_affine_w8a8_gemm,
    cutlass_int8_gemm,
    cutlass_w8a8_gemm,
    dequantize_affine,
    dequantize_symmetric,
    hadamard_mix,
    hadamard_power2,
)
from deployment.operator.w8a8_linear import quantize_activation


def reference_grouped_fht(
    input: torch.Tensor, groups: int, power2_size: int
) -> torch.Tensor:
    value = input.float().reshape(input.shape[0], groups, power2_size)
    stride = 1
    while stride < power2_size:
        blocks = value.reshape(*value.shape[:-1], -1, 2, stride)
        left = blocks[..., 0, :]
        right = blocks[..., 1, :]
        value = torch.stack((left + right, left - right), dim=-2).flatten(-3)
        stride *= 2
    return value


@torch.inference_mode()
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(2026)
    device = torch.device("cuda:0")

    # MQuant static scalar quantization.
    x = torch.randn((7, 128), device=device, dtype=torch.bfloat16)
    static_scale = torch.tensor([0.017], device=device, dtype=torch.bfloat16)
    actual_q = static_quantize(x, static_scale)
    expected_q = torch.clamp(
        torch.where(x.float() >= 0, x.float() / static_scale + 0.5,
                    x.float() / static_scale - 0.5),
        -128,
        127,
    ).to(torch.int8)
    torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=0)

    # Canonical centered-affine static quantization used by fused MQuant W8A8.
    affine_q, affine_row_sum = static_affine_quantize(x, static_scale)
    normalized = x.float() / static_scale.float()
    rounded = torch.where(normalized >= 0, normalized + 0.5, normalized - 0.5)
    expected_affine_q = (
        (rounded + 127.0).clamp(0.0, 254.0).to(torch.int16) - 128
    ).to(torch.int8)
    torch.testing.assert_close(affine_q, expected_affine_q, rtol=0, atol=0)
    torch.testing.assert_close(
        affine_row_sum,
        affine_q.to(torch.int32).sum(dim=1).to(torch.int32),
        rtol=0,
        atol=0,
    )
    canonical_affine_q = static_affine_canonical_quantize(x, static_scale)
    expected_canonical_q = rounded.clamp(-127.0, 127.0).to(torch.int8)
    torch.testing.assert_close(
        canonical_affine_q, expected_canonical_q, rtol=0, atol=0
    )

    # MBQ/QIG dynamic symmetric quant + CUTLASS, and MQuant static CUTLASS.
    n, k = 96, x.shape[1]
    signed_weight = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
    signed_weight_scale = torch.empty(n, device=device).uniform_(0.001, 0.01)
    dynamic_q, dynamic_scale = quantize_activation(x)
    for q, activation_scale in (
        (dynamic_q, dynamic_scale),
        (actual_q, static_scale),
    ):
        actual_symmetric = cutlass_w8a8_gemm(
            q, activation_scale, signed_weight, signed_weight_scale
        )
        split_symmetric = dequantize_symmetric(
            cutlass_int8_gemm(q, signed_weight),
            activation_scale,
            signed_weight_scale,
        )
        # FP32 represents this small integer dot product exactly and PyTorch
        # does not expose CUDA INT32 matmul.
        accumulator = q.float() @ signed_weight.float().t()
        scale_rows = activation_scale.float().reshape(-1, 1)
        expected_symmetric = (
            accumulator * scale_rows * signed_weight_scale[None, :]
        ).to(torch.bfloat16)
        torch.testing.assert_close(actual_symmetric, expected_symmetric, rtol=0, atol=0)
        torch.testing.assert_close(split_symmetric, actual_symmetric, rtol=0, atol=0)

    # MASQuant affine quantization and exact zero-point-corrected CUTLASS GEMM.
    q_a, scale_a, row_sum = affine_per_token_quantize(x)
    q_b = torch.randint(-128, 128, (n, k), device=device, dtype=torch.int8)
    scale_b = torch.empty(n, device=device).uniform_(0.001, 0.01).to(torch.bfloat16)
    column_sum = q_b.to(torch.int32).sum(dim=1).to(torch.int32)
    actual = cutlass_affine_w8a8_gemm(
        q_a, scale_a, row_sum, q_b, scale_b, column_sum
    )
    split_affine = dequantize_affine(
        cutlass_int8_gemm(q_a, q_b), row_sum, column_sum, scale_a, scale_b, k
    )
    expected = (
        (q_a.float() + 1.0) @ (q_b.float() + 1.0).t()
        * scale_a.float()[:, None]
        * scale_b.float()[None, :]
    ).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(split_affine, actual, rtol=0, atol=0)

    # Compact 1:1:1 modality slicing and per-modality smooth.
    assert modality_sizes(1) == (1, 0, 0)
    assert modality_sizes(16) == (6, 5, 5)
    sizes = modality_sizes(7)
    assert sizes == (3, 2, 2)
    offsets = (0, sizes[0], sizes[0] + sizes[1], sum(sizes))
    smooth = torch.empty((3, 128), device=device).uniform_(0.5, 2.0).to(torch.bfloat16)
    branches = tuple(
        smooth_slice(x[offsets[i] : offsets[i + 1]], smooth[i])
        for i in range(3)
    )
    assert tuple(branch.shape[0] for branch in branches) == sizes
    for modality, branch in enumerate(branches):
        reference = x[offsets[modality] : offsets[modality + 1]] / smooth[modality]
        torch.testing.assert_close(branch, reference, rtol=0, atol=0)

    # Complete MASQuant prepacked compact three-branch path.
    branch_outputs = []
    branch_references = []
    for branch in branches:
        branch_q, branch_scale, branch_row_sum = affine_per_token_quantize(branch)
        branch_weight = torch.randint(
            -128, 128, (n, k), device=device, dtype=torch.int8
        )
        branch_weight_scale = torch.empty(n, device=device).uniform_(
            0.001, 0.01
        ).to(torch.bfloat16)
        branch_column_sum = branch_weight.to(torch.int32).sum(dim=1).to(torch.int32)
        branch_outputs.append(
            cutlass_affine_w8a8_gemm(
                branch_q,
                branch_scale,
                branch_row_sum,
                branch_weight,
                branch_weight_scale,
                branch_column_sum,
            )
        )
        branch_references.append(
            (
                (branch_q.float() + 1.0) @ (branch_weight.float() + 1.0).t()
                * branch_scale.float()[:, None]
                * branch_weight_scale.float()[None, :]
            ).to(torch.bfloat16)
        )
    actual_mas = torch.cat(branch_outputs, dim=0)
    expected_mas = torch.cat(branch_references, dim=0)
    torch.testing.assert_close(actual_mas, expected_mas, rtol=0, atol=0)

    # MASQuant CMC runtime-only branch. A target ratio of 0.02 over 4096
    # features is rounded up from 81.92 to the Tensor-Core-friendly rank 96.
    assert aligned_cmc_rank(4096, 4096, 0.02, 16) == 96
    assert aligned_cmc_rank(4096, 24576, 0.02, 16) == 96
    cmc_rank = aligned_cmc_rank(k, n, 0.02, 16)
    cmc_l1 = torch.randn((k, cmc_rank), device=device, dtype=torch.bfloat16)
    cmc_l2 = torch.randn((cmc_rank, n), device=device, dtype=torch.bfloat16)
    vision_position = 1
    vision_cmc = cmc_compensate(
        branches[vision_position],
        branch_outputs[vision_position],
        cmc_l1,
        cmc_l2,
    )
    vision_reference = branch_outputs[vision_position] + (
        branches[vision_position] @ cmc_l1
    ) @ cmc_l2
    torch.testing.assert_close(vision_cmc, vision_reference, rtol=0, atol=0)
    # Text remains exactly on the base path, and text-only decode launches no CMC.
    torch.testing.assert_close(branch_outputs[0], branch_references[0], rtol=0, atol=0)
    assert not tuple(index for index, size in enumerate(modality_sizes(1)) if index and size)

    # Qwen3-VL 4B/8B/32B MQuant Down online Hadamard. These expected configs
    # are derived directly from MQuant's auto_pad_size/get_hadK rules.
    expected_hadamard_configs = {
        9728: (9984, 156, 64),
        12288: (12288, 12, 1024),
        25600: (26624, 52, 512),
    }
    official_matrix_sha256 = {
        12: "67507aecbe2abee5607ebc930edc6e70f5046bd415503c71e71ac7dc6ddc9e50",
        52: "9ee082772819b1055d61f2d6bc89d814caaeb2fdc5f4d8bb54317842856be195",
        156: "99a1b852ce559ffd6291cfc39889b4963b068b27116191ce7fc24efcacc538fd",
    }
    for original_k, expected_config in expected_hadamard_configs.items():
        config = mquant_down_hadamard_config(original_k)
        assert (
            config.effective_k,
            config.groups,
            config.power2_size,
        ) == expected_config
        assert config.effective_k == config.groups * config.power2_size
        x_had = torch.randn((1, original_k), device=device, dtype=torch.bfloat16)
        padded = torch.nn.functional.pad(
            x_had, (0, config.effective_k - config.original_k)
        )
        had_small = make_hadamard_matrix(config.groups, device)
        matrix_digest = hashlib.sha256(
            had_small.cpu().contiguous().numpy().tobytes()
        ).hexdigest()
        assert matrix_digest == official_matrix_sha256[config.groups]
        gram = had_small.float() @ had_small.float().t()
        torch.testing.assert_close(
            gram,
            torch.eye(config.groups, device=device) * config.groups,
            rtol=0,
            atol=0,
        )
        first_stage = hadamard_power2(padded, config.groups)
        actual_had = hadamard_mix(first_stage, had_small)
        reference_stage = (
            reference_grouped_fht(
                padded, config.groups, config.power2_size
            )
            / math.sqrt(config.effective_k)
        ).to(torch.bfloat16)
        expected_had = torch.einsum(
            "oi,mip->mop",
            had_small.float(),
            reference_stage.float(),
        ).reshape_as(padded).to(torch.bfloat16)
        torch.testing.assert_close(actual_had, expected_had, rtol=0, atol=0.125)
        norm_ratio = actual_had.float().norm() / padded.float().norm()
        assert abs(norm_ratio.item() - 1.0) < 5.0e-3

    print("All algorithm operator correctness checks passed.")


if __name__ == "__main__":
    main()
