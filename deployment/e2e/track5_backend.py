"""Qwen3-VL Linear wrapper for the corrected Track 5 affine W8A8 path."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn


from .kernels import (  # noqa: E402
    cutlass_affine_w8a8_gemm,
)

from .corrected_affine_quant import corrected_affine_per_token_quantize


class Track5AffineW8A8Linear(nn.Module):
    """Inference-only Linear using corrected quantization and Track 5 CUTLASS GEMM."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quantized_weight: Tensor,
        weight_scale: Tensor,
        weight_column_sum: Tensor,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        expected_weight_shape = (out_features, in_features)
        if quantized_weight.shape != expected_weight_shape or quantized_weight.dtype != torch.int8:
            raise ValueError(
                "quantized_weight must be INT8 with shape "
                f"{expected_weight_shape}, got {quantized_weight.dtype} "
                f"{tuple(quantized_weight.shape)}"
            )
        if weight_scale.shape != (out_features,) or weight_scale.dtype != torch.bfloat16:
            raise ValueError("weight_scale must be BF16 with shape [out_features]")
        if (
            weight_column_sum.shape != (out_features,)
            or weight_column_sum.dtype != torch.int32
        ):
            raise ValueError("weight_column_sum must be INT32 with shape [out_features]")
        if bias is not None and bias.shape != (out_features,):
            raise ValueError("bias must have shape [out_features]")

        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("quantized_weight", quantized_weight.contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())
        self.register_buffer("weight_column_sum", weight_column_sum.contiguous())
        self.register_buffer("bias", None if bias is None else bias.contiguous())

    @classmethod
    def from_artifact(cls, artifact: dict[str, Any]) -> "Track5AffineW8A8Linear":
        return cls(
            int(artifact["in_features"]),
            int(artifact["out_features"]),
            artifact["quantized_weight"],
            artifact["weight_scale"],
            artifact["weight_column_sum"],
            artifact.get("bias"),
        )

    def forward(self, input: Tensor) -> Tensor:
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("Track 5 affine W8A8 input must be CUDA BF16")
        if input.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input width {self.in_features}, got {input.shape[-1]}"
            )

        leading_shape = input.shape[:-1]
        rows = math.prod(leading_shape)
        if rows == 0:
            return input.new_empty((*leading_shape, self.out_features))
        input_2d = input.reshape(rows, self.in_features).contiguous()
        quantized, activation_scale, row_sum = corrected_affine_per_token_quantize(input_2d)
        output = cutlass_affine_w8a8_gemm(
            quantized,
            activation_scale,
            row_sum,
            self.quantized_weight,
            self.weight_scale,
            self.weight_column_sum,
        )
        if self.bias is not None:
            output.add_(self.bias)
        return output.reshape(*leading_shape, self.out_features)
