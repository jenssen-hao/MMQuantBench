"""Correctness checks for the public QQQ W4A8 backend interface."""

import torch

from deployment.operator.qqq_w4a8 import (
    QQQW4A8Linear,
    allocate_qqq_workspace,
    pack_qqq_affine_int4,
    pack_qqq_int4,
    pack_qqq_weight,
    quantize_activation,
    quantize_affine_activation,
    w4a8_qqq_affine_gemm,
    w4a8_qqq_gemm,
    w4a8_qqq_linear,
)


@torch.inference_mode()
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    m, k, n = 17, 4096, 4096
    weight = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    plain_scale = weight.float().abs().amax(dim=1, keepdim=True).clamp_min_(1e-8) / 7
    quantized_weight = torch.round(weight.float() / plain_scale).clamp(-7, 7)
    packed, packed_scale = pack_qqq_weight(weight, plain_scale)
    direct_packed, direct_scale = pack_qqq_int4(
        quantized_weight.to(torch.int8), plain_scale
    )
    affine_packed, affine_scale = pack_qqq_affine_int4(
        (quantized_weight + 7).to(torch.uint8), plain_scale, zero_point=7
    )
    channel_affine_packed, channel_affine_scale = pack_qqq_affine_int4(
        (quantized_weight + 7).to(torch.uint8),
        plain_scale,
        zero_point=torch.full((n,), 7, device=device, dtype=torch.int16),
    )
    assert torch.equal(direct_packed, packed)
    assert torch.equal(direct_scale, packed_scale)
    assert torch.equal(affine_packed, packed)
    assert torch.equal(affine_scale, packed_scale)
    assert torch.equal(channel_affine_packed, packed)
    assert torch.equal(channel_affine_scale, packed_scale)
    workspace = allocate_qqq_workspace(packed)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    quantized_input, activation_scale = quantize_activation(x)
    affine_input, affine_activation_scale = quantize_affine_activation(x)
    assert torch.equal(affine_input, quantized_input)
    assert torch.equal(affine_activation_scale, activation_scale)
    reference = (
        (quantized_input.float() @ quantized_weight.t())
        * activation_scale[:, None]
        * plain_scale.t()
    )

    for dtype, rtol, atol in (
        (torch.float16, 1e-3, 0.0625),
        (torch.bfloat16, 5e-3, 0.5),
    ):
        actual = w4a8_qqq_gemm(
            quantized_input,
            activation_scale,
            packed,
            packed_scale,
            output_dtype=dtype,
            workspace=workspace,
        )
        assert actual.dtype == dtype and actual.shape == (m, n)
        torch.testing.assert_close(
            actual, reference.to(dtype), rtol=rtol, atol=atol
        )
        affine_actual = w4a8_qqq_affine_gemm(
            affine_input,
            affine_activation_scale,
            affine_packed,
            affine_scale,
            output_dtype=dtype,
            workspace=workspace,
        )
        torch.testing.assert_close(affine_actual, actual, rtol=0, atol=0)

    functional = w4a8_qqq_linear(
        x,
        packed,
        packed_scale,
        output_dtype=torch.bfloat16,
        workspace=workspace,
    )
    torch.testing.assert_close(
        functional, reference.to(torch.bfloat16), rtol=5e-3, atol=0.5
    )

    # Exercise QQQ's multi-block/parallel path and a non-16-aligned M used by
    # the model benchmark.
    large_x = torch.randn((711, k), device=device, dtype=torch.bfloat16)
    large_q, large_scale = quantize_activation(large_x)
    large_reference = (
        (large_q.float() @ quantized_weight.t())
        * large_scale[:, None]
        * plain_scale.t()
    ).to(torch.bfloat16)
    large_actual = w4a8_qqq_gemm(
        large_q,
        large_scale,
        packed,
        packed_scale,
        output_dtype=torch.bfloat16,
        workspace=workspace,
    )
    torch.testing.assert_close(
        large_actual, large_reference, rtol=5e-3, atol=0.5
    )

    linear = torch.nn.Linear(k, n, bias=False, device=device, dtype=torch.bfloat16)
    linear.weight.copy_(weight)
    module = QQQW4A8Linear.from_float(linear, output_dtype=torch.bfloat16)
    module_output = module(x)
    torch.testing.assert_close(module_output, functional, rtol=0, atol=0)

    # BF16 retains its large exponent range. The same scaled accumulator
    # overflows the upstream FP16 epilogue but remains finite with BF16 output.
    large_activation_scale = torch.full_like(activation_scale, 1024.0)
    fp16 = w4a8_qqq_gemm(
        quantized_input,
        large_activation_scale,
        packed,
        packed_scale,
        output_dtype=torch.float16,
        workspace=workspace,
    )
    bf16 = w4a8_qqq_gemm(
        quantized_input,
        large_activation_scale,
        packed,
        packed_scale,
        output_dtype=torch.bfloat16,
        workspace=workspace,
    )
    assert torch.isinf(fp16).any()
    assert torch.isfinite(bf16).all()
    print("QQQ W4A8 FP16/BF16 interface checks passed.")


if __name__ == "__main__":
    main()
