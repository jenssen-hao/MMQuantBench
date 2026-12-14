"""Offline MQuant activation audit through the real module forward."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


@torch.inference_mode()
def capture_forward_codes(
    activation_module: nn.Module, uniform_quantizer: nn.Module, value: Tensor
) -> tuple[Tensor, Tensor, str]:
    """Observe quant() *inside* forward, including BaseQuantizer's FP32 cast.

    The temporary observer is for single-threaded offline auditing only. Calling
    UniformQuantizer.quant(value) directly would bypass the original forward's
    input conversion and is not an inference reference.
    """
    original_quant = uniform_quantizer.quant
    had_instance_override = "quant" in vars(uniform_quantizer)
    instance_override = vars(uniform_quantizer).get("quant")
    calls: list[tuple[Tensor, str]] = []

    def observe(inputs: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        codes = original_quant(inputs, *args, **kwargs)
        calls.append((codes.detach().clone(), str(inputs.dtype)))
        return codes

    uniform_quantizer.quant = observe
    try:
        output = activation_module(value)
    finally:
        if had_instance_override:
            uniform_quantizer.quant = instance_override
        else:
            delattr(uniform_quantizer, "quant")
    if len(calls) != 1:
        raise RuntimeError(f"expected one real quant() call, observed {len(calls)}")
    codes, input_dtype = calls[0]
    if input_dtype != "torch.float32":
        raise RuntimeError(f"original MQuant quant() received {input_dtype}, not FP32")
    return codes.to(torch.int16), output, input_dtype


@torch.inference_mode()
def compare_static_activation(
    activation_module: nn.Module,
    uniform_quantizer: nn.Module,
    value: Tensor,
    packed_scale: Tensor,
) -> dict[str, Any]:
    """Separate the legacy clipping defect from the invalid direct-call audit."""
    reference, output, input_dtype = capture_forward_codes(
        activation_module, uniform_quantizer, value
    )
    scale = uniform_quantizer.scale.float()
    zero_point = uniform_quantizer.zero_point.float()
    bounds = (uniform_quantizer.bit_type.lower_bound,
              uniform_quantizer.bit_type.upper_bound)
    signed = (value.float() / scale + zero_point).round().clamp(*bounds).short()
    expected_output = ((signed.float() - zero_point) * scale).to(value.dtype)
    legacy = (value.float() / packed_scale.float()).round().clamp(-127, 127).short()
    direct_internal = uniform_quantizer.quant(value).short()
    mismatches = reference != legacy
    return {
        "elements": value.numel(),
        "quant_input_dtype_from_real_forward": input_dtype,
        "forward_vs_fp32_signed_different_codes": (reference != signed).sum().item(),
        "forward_vs_fp32_signed_different_outputs": (output != expected_output).sum().item(),
        "legacy_different_codes": mismatches.sum().item(),
        "original_minus128_codes": (reference == -128).sum().item(),
        "legacy_mismatches_outside_minus128": (mismatches & (reference != -128)).sum().item(),
        "direct_internal_bf16_quant_vs_forward_different_codes": (direct_internal != reference).sum().item(),
    }
