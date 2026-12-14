"""Real Qwen3-VL text/vision routing and CUDA stage accounting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

import torch
from torch import Tensor, nn


T = TypeVar("T")


@dataclass(frozen=True)
class TokenRouting:
    text_mask: Tensor
    vision_mask: Tensor
    text_indices: Tensor
    vision_indices: Tensor
    text_rows: int
    vision_rows: int


class Qwen3VLModalityState:
    """Capture the exact visual token mask for each language-model forward."""

    def __init__(self, image_token_id: int) -> None:
        self.image_token_id = int(image_token_id)
        self._outer_mask: Tensor | None = None
        self._language_mask: Tensor | None = None
        self._cached_routing: TokenRouting | None = None
        self._cached_key: tuple[int, tuple[int, ...], torch.device] | None = None
        self.forward_index = -1
        self._handles: list[Any] = []

    def _clear_cache(self) -> None:
        self._cached_routing = None
        self._cached_key = None

    def install(self, model: nn.Module) -> None:
        if self._handles:
            raise RuntimeError("modality hooks are already installed")
        base = getattr(model, "model", None)
        language_model = getattr(base, "language_model", None)
        if language_model is None:
            raise TypeError("expected model.model.language_model")
        self._handles.append(
            model.register_forward_pre_hook(self._outer_pre_hook, with_kwargs=True)
        )
        self._handles.append(
            language_model.register_forward_pre_hook(
                self._language_pre_hook, with_kwargs=True
            )
        )

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _outer_pre_hook(
        self, _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        self.forward_index += 1
        self._language_mask = None
        self._clear_cache()
        self._outer_mask = (
            None if input_ids is None else input_ids.eq(self.image_token_id).detach()
        )

    def _language_pre_hook(
        self, _module: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        visual = kwargs.get("visual_pos_masks")
        self._language_mask = None if visual is None else visual.bool().detach()
        self._clear_cache()
        if self._language_mask is not None and self._outer_mask is not None:
            if self._language_mask.shape != self._outer_mask.shape:
                raise RuntimeError(
                    "Qwen3-VL visual_pos_masks and input_ids image mask shapes differ: "
                    f"{tuple(self._language_mask.shape)} != {tuple(self._outer_mask.shape)}"
                )
            if not torch.equal(self._language_mask, self._outer_mask):
                raise RuntimeError(
                    "Qwen3-VL visual_pos_masks disagree with image-token positions"
                )

    def set_for_test(self, vision_mask: Tensor | None) -> None:
        self.forward_index += 1
        self._outer_mask = None
        self._language_mask = vision_mask
        self._clear_cache()

    def routing_for(self, input: Tensor) -> TokenRouting:
        leading_shape = input.shape[:-1]
        key = (self.forward_index, tuple(leading_shape), input.device)
        if self._cached_key == key and self._cached_routing is not None:
            return self._cached_routing
        visual = self._language_mask
        if visual is None:
            visual = self._outer_mask
        if visual is None:
            visual = torch.zeros(leading_shape, dtype=torch.bool, device=input.device)
        else:
            visual = visual.to(device=input.device, dtype=torch.bool)
            if tuple(visual.shape) != tuple(leading_shape):
                raise RuntimeError(
                    "modality mask does not match Linear input rows: "
                    f"mask={tuple(visual.shape)}, input={tuple(leading_shape)}"
                )
        flat_vision = visual.reshape(-1)
        flat_text = ~flat_vision
        vision_indices = torch.nonzero(flat_vision, as_tuple=False).flatten()
        text_indices = torch.nonzero(flat_text, as_tuple=False).flatten()
        routing = TokenRouting(
            text_mask=flat_text,
            vision_mask=flat_vision,
            text_indices=text_indices,
            vision_indices=vision_indices,
            text_rows=int(text_indices.numel()),
            vision_rows=int(vision_indices.numel()),
        )
        self._cached_key = key
        self._cached_routing = routing
        return routing


class CudaStageAccumulator:
    """Collect per-operator CUDA event pairs without synchronizing in forward."""

    def __init__(self) -> None:
        self.enabled = False
        self._events: list[tuple[str, str, torch.cuda.Event, torch.cuda.Event]] = []

    def reset(self, *, enabled: bool) -> None:
        self.enabled = enabled
        self._events.clear()

    def measure(self, operator: str, stage: str, function: Callable[[], T]) -> T:
        if not self.enabled:
            return function()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = function()
        end.record()
        self._events.append((operator, stage, start, end))
        return result

    def totals_ms(self) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        for operator, stage, start, end in self._events:
            elapsed = float(start.elapsed_time(end))
            totals[stage] += elapsed
            totals[f"{operator}.{stage}"] += elapsed
        return dict(totals)


__all__ = [
    "CudaStageAccumulator",
    "Qwen3VLModalityState",
    "TokenRouting",
]
