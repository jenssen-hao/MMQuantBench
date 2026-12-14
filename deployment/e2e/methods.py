"""Apply the offline MBQ/QIG smoothing transformations without importing qmllm.

The two projects use the same serialized scale-record format and the same
deployment-time reparameterization. Keeping this small implementation here
avoids importing two incompatible packages that are both named ``qmllm``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import Tensor, nn


SUPPORTED_METHODS = ("mbq", "qig")


def scale_file_fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_module(modules: dict[str, nn.Module], name: str) -> nn.Module:
    try:
        return modules[name]
    except KeyError as exc:
        raise KeyError(f"scale cache refers to missing model module: {name}") from exc


@torch.no_grad()
def _scale_norm_to_linears(norm: nn.Module, linears: Iterable[nn.Module], scale: Tensor) -> None:
    if not hasattr(norm, "weight") or norm.weight is None or norm.weight.ndim != 1:
        raise TypeError(f"expected a LayerNorm/RMSNorm-like module, got {type(norm).__name__}")
    local_scale = scale.to(device=norm.weight.device, dtype=norm.weight.dtype)
    if local_scale.shape != norm.weight.shape:
        raise ValueError(
            f"norm scale shape {tuple(local_scale.shape)} does not match {tuple(norm.weight.shape)}"
        )
    norm.weight.div_(local_scale)
    bias = getattr(norm, "bias", None)
    if bias is not None:
        bias.div_(local_scale.to(dtype=bias.dtype))
    for linear in linears:
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"expected nn.Linear after norm, got {type(linear).__name__}")
        linear.weight.mul_(local_scale.to(linear.weight).reshape(1, -1))


@torch.no_grad()
def _scale_linear_to_linear(first: nn.Linear, second: nn.Linear, scale: Tensor) -> None:
    local_scale = scale.to(device=first.weight.device, dtype=first.weight.dtype).reshape(-1)
    if local_scale.numel() > first.out_features or local_scale.numel() != second.in_features:
        raise ValueError(
            "linear-to-linear scale must fit the first output and equal the second input size"
        )
    # This intentionally matches the MBQ/QIG reference implementation, which
    # scales the final rows when the first projection has extra output rows.
    first.weight[-local_scale.numel() :].div_(local_scale.reshape(-1, 1))
    if first.bias is not None:
        first.bias[-local_scale.numel() :].div_(local_scale.to(first.bias))
    second.weight.mul_(local_scale.to(second.weight).reshape(1, -1))


def load_scale_records(path: str | Path) -> list[tuple[str, tuple[str, ...], Tensor]]:
    payload: Any = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "scale" not in payload:
        raise ValueError(f"invalid MBQ/QIG scale cache: {path}")
    records = []
    for index, record in enumerate(payload["scale"]):
        if not isinstance(record, (tuple, list)) or len(record) != 3:
            raise ValueError(f"invalid scale record {index} in {path}")
        previous, following, scale = record
        if isinstance(following, str):
            following = (following,)
        else:
            following = tuple(following)
        if not isinstance(previous, str) or not all(isinstance(item, str) for item in following):
            raise TypeError(f"invalid module names in scale record {index}")
        if not isinstance(scale, Tensor) or scale.ndim != 1:
            raise TypeError(f"invalid scale tensor in record {index}")
        records.append((previous, following, scale))
    return records


@torch.no_grad()
def apply_method_scales(model: nn.Module, method: str, scale_path: str | Path) -> int:
    """Apply MBQ or QIG scale records to a freshly loaded HF model."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"method must be one of {SUPPORTED_METHODS}, got {method!r}")
    modules = dict(model.named_modules())
    records = load_scale_records(scale_path)
    for previous_name, following_names, scale in records:
        previous = _get_module(modules, previous_name)
        following = [_get_module(modules, name) for name in following_names]
        if isinstance(previous, nn.Linear):
            if len(following) != 1 or not isinstance(following[0], nn.Linear):
                raise TypeError("linear-to-linear smoothing requires exactly one following Linear")
            _scale_linear_to_linear(previous, following[0], scale)
        else:
            _scale_norm_to_linears(previous, following, scale)
    return len(records)
