"""Opt-in MASQuant decode adapters; modality transforms and prefill stay intact."""

import math

import torch

from .kernels import smooth_slice

from .fused_decode import gemv
from .masquant_w8a8_backend import MASQuantCMCOperator, MASQuantSplitOperator
from .modality_routing import TokenRouting


class FusedMASQuantCMCOperator(MASQuantCMCOperator):
    def forward_parts(self, input):
        if not self.fused_decode_enabled or input.numel() != self.in_features:
            return super().forward_parts(input)
        routing = self._routing.routing_for(input)
        if routing.vision_rows:
            return super().forward_parts(input)
        value, routing = self._begin(input)
        outputs = []
        for part in self.parts:
            # Keep the exact original BF16 transform, including its rounding.
            transformed = torch.where(
                routing.vision_mask[:, None],
                value / part.vision_scale,
                value / part.text_scale,
            )
            output = gemv(transformed, part.quantized_weight, part.weight_scale,
                          part.weight_column_sum, part.bias, out=part.decode_output)
            self._record_finite(output)
            outputs.append(output.view(*input.shape[:-1], part.out_features))
        return tuple(outputs)


class FusedMASQuantSplitOperator(MASQuantSplitOperator):
    def forward_parts(self, input):
        if not self.fused_decode_enabled or input.numel() != self.in_features:
            return super().forward_parts(input)
        routing = self._routing.routing_for(input)
        if routing.vision_rows:
            return super().forward_parts(input)
        value, _ = self._begin(input)
        outputs = []
        for part in self.parts:
            weight = part["text"]
            transformed = smooth_slice(value, weight.smooth_scale)
            output = gemv(transformed, weight.quantized_weight, weight.weight_scale,
                          weight.weight_column_sum, weight.bias, out=weight.decode_output)
            self._record_finite(output)
            outputs.append(output.view(*input.shape[:-1], weight.out_features))
        return tuple(outputs)


def convert_operator(operator):
    if type(operator) is MASQuantCMCOperator:
        operator.__class__ = FusedMASQuantCMCOperator
        weights = list(operator.parts)
    elif type(operator) is MASQuantSplitOperator:
        operator.__class__ = FusedMASQuantSplitOperator
        weights = [part["text"] for part in operator.parts]
    else:
        return False
    for weight in weights:
        weight.register_buffer("decode_output", torch.empty(
            (1, weight.out_features), device=weight.quantized_weight.device,
            dtype=torch.bfloat16), persistent=False)
    operator.fused_decode_enabled = True
    return True


def install_capture_routing(runtime, device):
    """Give a captured text decode its fixed routing without CUDA nonzero.

    Eager forwards, all prefills, and graph setup's reference continue to use
    the original real modality masks. Qwen3-VL's cached decode has no visual
    embedding input. Its one row is text, so capture can retain known indices
    instead of executing the original dynamically sized nonzero operation.
    Both original and optimized MASQuant graphs use this same adapter.
    """
    state = runtime.routing
    original = state.routing_for
    fixed = TokenRouting(
        text_mask=torch.ones(1, dtype=torch.bool, device=device),
        vision_mask=torch.zeros(1, dtype=torch.bool, device=device),
        text_indices=torch.zeros(1, dtype=torch.long, device=device),
        vision_indices=torch.empty(0, dtype=torch.long, device=device),
        text_rows=1, vision_rows=0,
    )
    state._graph_text_routing = fixed  # Own every tensor referenced by a graph.

    def routing_for(input):
        if input.is_cuda and torch.cuda.is_current_stream_capturing():
            if math.prod(input.shape[:-1]) != 1 or state._language_mask is not None:
                raise RuntimeError("MASQuant graph capture requires one text-only decode row")
            return fixed
        return original(input)

    state.routing_for = routing_for
