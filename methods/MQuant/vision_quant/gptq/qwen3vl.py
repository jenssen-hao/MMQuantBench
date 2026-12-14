"""Plain GPTQ weight quantization for Qwen3-VL vision transformer blocks.

This integration intentionally does not use MQuant's visual rotations,
Hadamard transforms, layer-norm fusion, or activation wrappers.  GPTQ is
applied only to the four Linear layers in every ViT block; patch embedding and
the main/deepstack visual mergers remain in the model's original dtype.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gptq import GPTQ
from .quant import Quantizer


_LINEAR_PATHS = (
    "attn.qkv",
    "attn.proj",
    "mlp.linear_fc1",
    "mlp.linear_fc2",
)


class _FirstVisionBlockCaptured(Exception):
    """Stop a multimodal calibration forward after capturing ViT inputs."""


def _resolve_child(module: nn.Module, path: str) -> nn.Module:
    child = module
    for part in path.split("."):
        child = getattr(child, part)
    return child


def _replace_child(module: nn.Module, path: str, replacement: nn.Module) -> None:
    parts = path.split(".")
    parent = module
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def _detach_to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(_detach_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_detach_to_cpu(item) for item in value]
    if isinstance(value, dict):
        return {key: _detach_to_cpu(item) for key, item in value.items()}
    return value


def _to_device(value, device: torch.device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    return value


def _module_device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


def _hidden_states(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise TypeError(f"Unexpected Qwen3-VL vision block output: {type(output)!r}.")


def _fake_quantize_activation(inputs: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = inputs.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / qmax
    return (inputs / scale).round().clamp(-qmax, qmax) * scale


class ActivationQuantLinear(nn.Module):
    """Preserve a GPTQ-quantized Linear and fake-quantize its input per token."""

    def __init__(self, module: nn.Linear, activation_bits: int):
        super().__init__()
        if not isinstance(module, nn.Linear):
            raise TypeError("ActivationQuantLinear expects nn.Linear.")
        if not 2 <= activation_bits <= 8:
            raise ValueError("Activation bits must be between 2 and 8.")
        self.module = module
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.activation_bits = activation_bits

    @property
    def weight(self):
        return self.module.weight

    @property
    def bias(self):
        return self.module.bias

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        quantized = _fake_quantize_activation(inputs, self.activation_bits)
        return F.linear(quantized, self.module.weight, self.module.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"A{self.activation_bits}, bias={self.bias is not None}"
        )


@dataclass(frozen=True)
class GPTQQuantizationSummary:
    num_blocks: int
    num_quantized_linears: int
    num_samples: int
    weight_bits: int
    activation_bits: int


def _capture_first_block_inputs(
    vision_model: nn.Module,
    run_samples: Iterable[Callable[[], None]],
    num_samples: int,
):
    blocks = getattr(vision_model, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise TypeError("Expected a Qwen3-VL vision model with non-empty .blocks.")

    captured = []
    first_block = blocks[0]
    original_forward = first_block.forward

    def capture_forward(*args, **kwargs):
        if not args or not torch.is_tensor(args[0]):
            raise TypeError("Qwen3-VL vision block did not receive tensor hidden states.")
        captured.append(
            (
                _detach_to_cpu(args[0]),
                _detach_to_cpu(args[1:]),
                _detach_to_cpu(kwargs),
            )
        )
        raise _FirstVisionBlockCaptured

    first_block.forward = capture_forward
    try:
        for run_sample in run_samples:
            if len(captured) >= num_samples:
                break
            try:
                run_sample()
            except _FirstVisionBlockCaptured:
                pass
    finally:
        first_block.forward = original_forward

    if not captured:
        raise RuntimeError(
            "No Qwen3-VL ViT GPTQ calibration sample reached the first vision block."
        )
    return captured


@torch.no_grad()
def apply_qwen3vl_vision_gptq(
    vision_model: nn.Module,
    run_samples: Iterable[Callable[[], None]],
    num_samples: int,
    weight_bits: int = 4,
    activation_bits: int = 8,
    percdamp: float = 0.01,
    groupsize: int = -1,
    act_order: bool = False,
    symmetric: bool = True,
) -> GPTQQuantizationSummary:
    """Calibrate and fake-quantize Qwen3-VL ViT blocks with plain GPTQ."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if not 2 <= weight_bits <= 8:
        raise ValueError("GPTQ weight bits must be between 2 and 8.")
    if not 2 <= activation_bits <= 8:
        raise ValueError("Activation bits must be between 2 and 8.")
    if percdamp < 0:
        raise ValueError("percdamp must be non-negative.")
    if groupsize == 0 or groupsize < -1:
        raise ValueError("groupsize must be -1 or a positive integer.")

    blocks = getattr(vision_model, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise TypeError("Expected a Qwen3-VL vision model with non-empty .blocks.")
    for block_idx, block in enumerate(blocks):
        for path in _LINEAR_PATHS:
            if not isinstance(_resolve_child(block, path), nn.Linear):
                raise TypeError(
                    f"blocks.{block_idx}.{path} must be nn.Linear before ViT GPTQ."
                )

    samples = _capture_first_block_inputs(vision_model, run_samples, num_samples)

    for block_idx, block in enumerate(blocks):
        device = _module_device(block)

        def replay(sample):
            hidden, extra_args, kwargs = sample
            hidden = hidden.to(device)
            extra_args = _to_device(extra_args, device)
            kwargs = _to_device(kwargs, device)
            return _hidden_states(block(hidden, *extra_args, **kwargs))

        for path in _LINEAR_PATHS:
            linear = _resolve_child(block, path)
            gptq = GPTQ(linear)
            gptq.quantizer = Quantizer()
            gptq.quantizer.configure(
                weight_bits,
                perchannel=True,
                sym=symmetric,
                mse=False,
            )

            def add_batch(_module, inputs, output):
                gptq.add_batch(inputs[0].detach(), output.detach())

            handle = linear.register_forward_hook(add_batch)
            try:
                for sample in samples:
                    replay(sample)
            finally:
                handle.remove()

            gptq.fasterquant(
                percdamp=percdamp,
                groupsize=groupsize,
                actorder=act_order,
                static_groups=False,
            )
            gptq.free()

        next_samples = []
        for sample in samples:
            hidden = replay(sample).detach().cpu()
            next_samples.append((hidden, sample[1], sample[2]))
        samples = next_samples
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for block in blocks:
        for path in _LINEAR_PATHS:
            linear = _resolve_child(block, path)
            _replace_child(block, path, ActivationQuantLinear(linear, activation_bits))

    return GPTQQuantizationSummary(
        num_blocks=len(blocks),
        num_quantized_linears=len(blocks) * len(_LINEAR_PATHS),
        num_samples=len(samples),
        weight_bits=weight_bits,
        activation_bits=activation_bits,
    )
