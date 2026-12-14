"""Runtime probes for MBQ/QIG/MASQuant/MQuant quantization scale shapes.

This module is intentionally dependency-light and is meant to be injected into
the existing evaluation commands through sitecustomize. It records JSONL events
without changing algorithm semantics.
"""

from __future__ import annotations

import builtins
import functools
import inspect
import json
import os
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Iterable, Optional


_INSTALLED = False
_PATCHING = False
_ORIG_IMPORT = None
_LOCK = threading.RLock()
_PATCHED = set()
_COUNTS: Dict[str, int] = {}

_LOG_PATH = os.getenv(
    "QUANT_SHAPE_LOG",
    os.path.join(tempfile.gettempdir(), "quant_shape_probe.jsonl"),
)
_MAX_EVENTS_PER_KEY = int(os.getenv("QUANT_SHAPE_PROBE_MAX_EVENTS", "8"))
_MAX_SCALE_ITEMS = int(os.getenv("QUANT_SHAPE_PROBE_MAX_SCALE_ITEMS", "2000"))
_STDERR = str(os.getenv("QUANT_SHAPE_PROBE_STDERR", "0")).lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def install() -> None:
    """Install import-time monkeypatches."""

    global _INSTALLED, _ORIG_IMPORT
    if _INSTALLED:
        return
    _INSTALLED = True
    _ORIG_IMPORT = builtins.__import__
    builtins.__import__ = _import_hook
    _emit("probe_install", log_path=_LOG_PATH, argv=sys.argv, python=sys.executable)
    _patch_loaded_modules()


def _import_hook(name, globals=None, locals=None, fromlist=(), level=0):
    module = _ORIG_IMPORT(name, globals, locals, fromlist, level)
    root = name.split(".", 1)[0]
    if root in {"qmllm", "quantize", "fake_quant"}:
        _patch_loaded_modules()
    return module


def _patch_loaded_modules() -> None:
    global _PATCHING
    if _PATCHING:
        return
    _PATCHING = True
    try:
        modules = dict(sys.modules)
        for name, module in modules.items():
            if module is None:
                continue
            if name == "qmllm.quantization.quant_funcs":
                _patch_mbq_qig_quant_funcs(module)
            elif name == "qmllm.quantization.qlinear":
                _patch_mbq_qig_qlinear(module)
            elif name in _MBQ_QIG_SCALE_MODULES:
                _patch_apply_scale_module(module)
            elif name == "quantize.quantizer":
                _patch_masquant_quantizer(module)
            elif name == "quantize.int_linear":
                _patch_masquant_int_linear(module)
            elif name == "fake_quant.quant_utils":
                _patch_mquant_quant_utils(module)
            elif name == "fake_quant.gptq.gptq_utils":
                _patch_mquant_gptq_utils(module)
            elif name == "fake_quant.quantizer.uniform":
                _patch_mquant_uniform_quantizer(module)
    finally:
        _PATCHING = False


def _already(key: str) -> bool:
    if key in _PATCHED:
        return True
    _PATCHED.add(key)
    return False


def _shape(x: Any) -> Optional[list]:
    if hasattr(x, "shape"):
        return [int(v) for v in tuple(x.shape)]
    return None


def _dtype(x: Any) -> Optional[str]:
    return str(getattr(x, "dtype", None)) if hasattr(x, "dtype") else None


def _device(x: Any) -> Optional[str]:
    return str(getattr(x, "device", None)) if hasattr(x, "device") else None


def _tensor_meta(x: Any) -> Dict[str, Any]:
    if x is None:
        return {"is_none": True}
    if hasattr(x, "shape"):
        out = {"shape": _shape(x), "dtype": _dtype(x), "device": _device(x)}
        try:
            out["requires_grad"] = bool(getattr(x, "requires_grad", False))
        except Exception:
            pass
        return out
    return {"type": type(x).__name__, "repr": repr(x)[:120]}


def _project_from_module(module: Any = None) -> Optional[str]:
    path = str(getattr(module, "__file__", "") or "")
    for project in ("MBQ", "QIG", "MASQuant", "MQuant"):
        if f"/{project}/" in path or path.endswith(f"/{project}"):
            return project
    cwd = os.getcwd()
    for project in ("MBQ", "QIG", "MASQuant", "MQuant"):
        if cwd.endswith(f"/{project}") or f"/{project}/" in cwd:
            return project
    return None


def _callsite() -> Dict[str, Any]:
    for frame in inspect.stack()[2:10]:
        filename = frame.filename
        if "quant_shape_probe.py" in filename:
            continue
        return {
            "file": filename,
            "line": frame.lineno,
            "function": frame.function,
        }
    return {}


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return repr(obj)


def _event_key(event: Dict[str, Any]) -> str:
    parts = [
        str(event.get("event")),
        str(event.get("project")),
        str(event.get("owner")),
        str(event.get("quantizer_kind")),
        str(event.get("module_name")),
        str(event.get("granularity")),
        str(event.get("n_bits")),
        str(event.get("symmetric")),
        str(event.get("disable_zero_point")),
        str(event.get("group_size")),
        str(event.get("scale_shape")),
        str(event.get("zero_shape")),
    ]
    return "|".join(parts)


def _emit(event_name: str, **fields: Any) -> None:
    event = {
        "time": time.time(),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "event": event_name,
    }
    event.update(fields)
    key = _event_key(event)
    with _LOCK:
        count = _COUNTS.get(key, 0)
        if count >= _MAX_EVENTS_PER_KEY:
            return
        _COUNTS[key] = count + 1
        line = json.dumps(event, ensure_ascii=False, default=_json_default)
        os.makedirs(os.path.dirname(_LOG_PATH) or ".", exist_ok=True)
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if _STDERR:
            print("[quant-shape-probe]", line, file=sys.stderr)


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


def _numel_from_shape(shape: Iterable[int]) -> int:
    value = 1
    for item in shape:
        value *= int(item)
    return value


def _infer_affine_kind(
    symmetric: bool,
    disable_zero_point: bool,
    qmin: Optional[int] = None,
    qmax: Optional[int] = None,
) -> str:
    if disable_zero_point:
        return "signed_symmetric_no_zero_point"
    if symmetric:
        if qmin == 0:
            return "unsigned_affine_centered_zero"
        return "signed_symmetric_zero_point_zero"
    return "asymmetric_affine_minmax"


def _infer_mbq_qig_role(callsite: Dict[str, Any]) -> str:
    text = f"{callsite.get('function', '')} {callsite.get('file', '')}".lower()
    if "activation" in text or "act_quant" in text or "walinear.forward" in text:
        return "activation"
    if "weight" in text or "from_float" in text or "pseudo_quantize_model_weight" in text:
        return "weight"
    return "unknown"


def _mbq_qig_schedule(role: str) -> str:
    if role == "activation":
        return "dynamic_per_forward"
    if role == "weight":
        return "static_precomputed_fake_quant"
    return "unknown"


def _masquant_schedule(kind: Optional[str], method: Optional[str] = None, mode: Optional[str] = None) -> str:
    if kind == "activation":
        return "dynamic_per_forward"
    if kind == "weight":
        if method == "forward_mas_infer" or mode == "infer":
            return "static_precomputed_q_weight"
        return "dynamic_per_forward_fake_weight"
    return "unknown"


def _mquant_activation_schedule(static: bool, calibrate: bool = False, quant: bool = False) -> str:
    if static:
        if calibrate:
            return "static_calibration_observer_update"
        if quant:
            return "static_calibrated"
        return "static_calibrated"
    return "dynamic_per_forward"


def _mquant_weight_schedule() -> str:
    return "static_precomputed_gptq_or_rtn"


def _infer_pseudo_quant_shapes(tensor, n_bits, zero_point, q_group_size, per_tensor):
    org_shape = _shape(tensor) or []
    matrix_shape = list(org_shape)
    granularity = "unknown"
    scale_shape = None
    zero_shape = None

    if q_group_size and q_group_size > 0:
        rows = _numel_from_shape(org_shape) // int(q_group_size)
        matrix_shape = [rows, int(q_group_size)]
        granularity = f"per_group_last_dim_{q_group_size}"
        if len(org_shape) == 2:
            scale_shape = [org_shape[0], org_shape[1] // int(q_group_size)]
            zero_shape = scale_shape if zero_point else []
        else:
            scale_shape = [rows, 1]
            zero_shape = scale_shape if zero_point else []
    elif per_tensor:
        matrix_shape = [1, _numel_from_shape(org_shape)]
        granularity = "per_tensor"
        scale_shape = [1, 1]
        zero_shape = [1, 1] if zero_point else []
    elif len(org_shape) >= 1:
        rows = _numel_from_shape(org_shape[:-1]) if len(org_shape) > 1 else 1
        matrix_shape = [rows, org_shape[-1]]
        granularity = "per_row_last_dim"
        scale_shape = [rows, 1]
        zero_shape = [rows, 1] if zero_point else []

    return {
        "input_shape": org_shape,
        "matrix_shape": matrix_shape,
        "scale_shape": scale_shape,
        "zero_shape": zero_shape,
        "granularity": granularity,
        "n_bits": int(n_bits),
        "zero_point_enabled": bool(zero_point),
        "q_group_size": int(q_group_size) if q_group_size is not None else None,
        "per_tensor": bool(per_tensor),
    }


_MBQ_QIG_SCALE_MODULES = {
    "qmllm.methods.mbq.quantize.pre_quant",
    "qmllm.methods.mbq.quantize.auto_scale",
    "qmllm.methods.mbq.quantize.auto_scale_wa",
    "qmllm.methods.mbq.quantize.auto_scale_distort",
    "qmllm.methods.mbq.quantize.auto_scale_wa_distort",
    "qmllm.methods.qig.quantize.pre_quant",
    "qmllm.methods.qig.quantize.auto_scale",
    "qmllm.methods.qig.quantize.auto_scale_wa",
    "qmllm.methods.qig.quantize.auto_scale_distort",
    "qmllm.methods.qig.quantize.auto_scale_wa_distort",
}


def _patch_mbq_qig_quant_funcs(module) -> None:
    key = f"{module.__name__}.pseudo_quantize_tensor"
    if _already(key) or not hasattr(module, "pseudo_quantize_tensor"):
        return
    orig = module.pseudo_quantize_tensor

    @functools.wraps(orig)
    def wrapped(tensor, n_bits=8, zero_point=True, q_group_size=-1, per_tensor=False, inplace=False):
        inferred = _infer_pseudo_quant_shapes(
            tensor=tensor,
            n_bits=n_bits,
            zero_point=zero_point,
            q_group_size=q_group_size,
            per_tensor=per_tensor,
        )
        project = _project_from_module(module)
        quant_mode = "asymmetric_affine_minmax" if zero_point else "signed_symmetric_absmax"
        callsite = _callsite()
        tensor_role = _infer_mbq_qig_role(callsite)
        quant_schedule = _mbq_qig_schedule(tensor_role)
        _emit(
            "mbq_qig_pseudo_quantize_tensor",
            project=project,
            module_name=module.__name__,
            input=_tensor_meta(tensor),
            inplace=bool(inplace),
            tensor_role=tensor_role,
            quant_schedule=quant_schedule,
            weight_quant_schedule=quant_schedule if tensor_role == "weight" else None,
            activation_quant_schedule=quant_schedule if tensor_role == "activation" else None,
            quant_mode=quant_mode,
            callsite=callsite,
            **inferred,
        )
        return orig(
            tensor,
            n_bits=n_bits,
            zero_point=zero_point,
            q_group_size=q_group_size,
            per_tensor=per_tensor,
            inplace=inplace,
        )

    module.pseudo_quantize_tensor = wrapped


def _patch_mbq_qig_qlinear(module) -> None:
    cls = getattr(module, "WALinear", None)
    if cls is None:
        return
    key = f"{module.__name__}.WALinear.from_float"
    if not _already(key):
        orig_from_float = cls.from_float

        @functools.wraps(orig_from_float)
        def wrapped_from_float(
            linear,
            weight_quant="per_channel",
            act_quant="per_token",
            w_bit=4,
            a_bit=8,
            weight_group=128,
            quantize_output=False,
        ):
            weight = getattr(linear, "weight", None)
            w_shape = _shape(weight) or []
            if weight_quant == "per_channel" and len(w_shape) == 2:
                w_scale_shape = [w_shape[0], 1]
                w_granularity = "per_output_channel"
            elif weight_quant == "per_group" and len(w_shape) == 2:
                w_scale_shape = [w_shape[0], w_shape[1] // int(weight_group)]
                w_granularity = f"per_output_channel_per_group_{weight_group}"
            elif weight_quant == "per_tensor":
                w_scale_shape = [1, 1]
                w_granularity = "per_tensor"
            else:
                w_scale_shape = None
                w_granularity = weight_quant
            _emit(
                "mbq_qig_walinear_from_float",
                project=_project_from_module(module),
                module_name=module.__name__,
                owner=getattr(linear, "_qsp_name", None),
                weight=_tensor_meta(weight),
                bias=_tensor_meta(getattr(linear, "bias", None)),
                weight_quant=weight_quant,
                act_quant=act_quant,
                w_bit=int(w_bit),
                a_bit=int(a_bit),
                weight_group=int(weight_group),
                weight_scale_shape=w_scale_shape,
                granularity=w_granularity,
                weight_quant_mode="signed_symmetric_absmax",
                act_quant_mode="signed_symmetric_absmax",
                weight_quant_schedule="static_precomputed_fake_quant",
                activation_quant_schedule="dynamic_per_forward",
                callsite=_callsite(),
            )
            out = orig_from_float(
                linear,
                weight_quant=weight_quant,
                act_quant=act_quant,
                w_bit=w_bit,
                a_bit=a_bit,
                weight_group=weight_group,
                quantize_output=quantize_output,
            )
            return out

        cls.from_float = staticmethod(wrapped_from_float)

    key = f"{module.__name__}.WALinear.forward"
    if _already(key):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def wrapped_forward(self, x):
        x_shape = _shape(x) or []
        if getattr(self, "act_quant_name", None) == "per_token" and x_shape:
            act_scale_shape = [_numel_from_shape(x_shape[:-1]), 1]
            act_granularity = "per_token_last_dim"
        elif getattr(self, "act_quant_name", None) == "per_tensor":
            act_scale_shape = [1, 1]
            act_granularity = "per_tensor"
        else:
            act_scale_shape = None
            act_granularity = getattr(self, "act_quant_name", None)
        _emit(
            "mbq_qig_walinear_forward",
            project=_project_from_module(module),
            module_name=module.__name__,
            input=_tensor_meta(x),
            weight=_tensor_meta(getattr(self, "weight", None)),
            bias=_tensor_meta(getattr(self, "bias", None)),
            a_bit=int(getattr(self, "a_bit", -1)),
            w_bit=int(getattr(self, "w_bit", -1)),
            act_quant=getattr(self, "act_quant_name", None),
            weight_quant=getattr(self, "weight_quant_name", None),
            act_scale_shape=act_scale_shape,
            granularity=act_granularity,
            act_quant_mode="signed_symmetric_absmax",
            weight_quant_schedule="static_precomputed_fake_quant",
            activation_quant_schedule="dynamic_per_forward",
        )
        return orig_forward(self, x)

    cls.forward = wrapped_forward


def _patch_apply_scale_module(module) -> None:
    if not hasattr(module, "apply_scale"):
        return
    key = f"{module.__name__}.apply_scale"
    if _already(key):
        return
    orig = module.apply_scale

    @functools.wraps(orig)
    def wrapped(module_arg, scales_list, input_feat_dict=None):
        project = _project_from_module(module)
        for idx, item in enumerate(scales_list or []):
            if idx >= _MAX_SCALE_ITEMS:
                break
            try:
                prev_op_name, layer_names, scales = item
            except Exception:
                prev_op_name, layer_names, scales = None, None, None
            _emit(
                "mbq_qig_apply_scale",
                project=project,
                module_name=module.__name__,
                index=idx,
                prev_op_name=prev_op_name,
                layer_names=layer_names,
                smooth_scale=_tensor_meta(scales),
                scale_shape=_shape(scales),
                scale_dtype=_dtype(scales),
                granularity="per_hidden_channel",
                has_input_feat_dict=input_feat_dict is not None,
                callsite=_callsite(),
            )
        return orig(module_arg, scales_list, input_feat_dict=input_feat_dict)

    module.apply_scale = wrapped


def _patch_masquant_quantizer(module) -> None:
    cls = getattr(module, "UniformAffineQuantizer", None)
    if cls is None:
        return
    key = f"{module.__name__}.UniformAffineQuantizer.__init__"
    if not _already(key):
        orig_init = cls.__init__

        @functools.wraps(orig_init)
        def wrapped_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            _emit(
                "masquant_uniform_quantizer_init",
                project="MASQuant",
                module_name=module.__name__,
                n_bits=int(getattr(self, "n_bits", -1)),
                symmetric=bool(getattr(self, "symmetric", False)),
                disable_zero_point=bool(getattr(self, "disable_zero_point", False)),
                qmin=int(getattr(self, "qmin", 0)),
                qmax=int(getattr(self, "qmax", 0)),
                group_size=getattr(self, "group_size", None),
                dynamic_method=getattr(self, "dynamic_method", None),
                quant_mode=_infer_affine_kind(
                    bool(getattr(self, "symmetric", False)),
                    bool(getattr(self, "disable_zero_point", False)),
                    int(getattr(self, "qmin", 0)),
                    int(getattr(self, "qmax", 0)),
                ),
            )

        cls.__init__ = wrapped_init

    key = f"{module.__name__}.UniformAffineQuantizer.forward"
    if not _already(key):
        orig_forward = cls.forward

        @functools.wraps(orig_forward)
        def wrapped_forward(self, x):
            out = orig_forward(self, x)
            scale = _safe_getattr(self, "scale")
            zero = _safe_getattr(self, "round_zero_point")
            qmin = int(getattr(self, "qmin", 0))
            qmax = int(getattr(self, "qmax", 0))
            owner_kind = getattr(self, "_qsp_kind", None)
            group_size = getattr(self, "group_size", None)
            quant_schedule = _masquant_schedule(owner_kind)
            if group_size:
                granularity = f"per_row_group_{group_size}"
            elif getattr(self, "dynamic_method", None) == "per_channel" or owner_kind == "weight":
                granularity = "per_output_channel"
            else:
                granularity = "per_token_last_dim"
            _emit(
                "masquant_uniform_quantizer_forward",
                project="MASQuant",
                module_name=module.__name__,
                owner=getattr(self, "_qsp_owner", None),
                quantizer_kind=owner_kind,
                input=_tensor_meta(x),
                output=_tensor_meta(out),
                scale=_tensor_meta(scale),
                zero=_tensor_meta(zero),
                scale_shape=_shape(scale),
                zero_shape=_shape(zero),
                scale_dtype=_dtype(scale),
                zero_dtype=_dtype(zero),
                n_bits=int(getattr(self, "n_bits", -1)),
                symmetric=bool(getattr(self, "symmetric", False)),
                disable_zero_point=bool(getattr(self, "disable_zero_point", False)),
                qmin=qmin,
                qmax=qmax,
                group_size=group_size,
                dynamic_method=getattr(self, "dynamic_method", None),
                granularity=granularity,
                quant_schedule=quant_schedule,
                weight_quant_schedule=quant_schedule if owner_kind == "weight" else None,
                activation_quant_schedule=quant_schedule if owner_kind == "activation" else None,
                quant_mode=_infer_affine_kind(
                    bool(getattr(self, "symmetric", False)),
                    bool(getattr(self, "disable_zero_point", False)),
                    qmin,
                    qmax,
                ),
                callsite=_callsite(),
            )
            return out

        cls.forward = wrapped_forward


def _patch_masquant_int_linear(module) -> None:
    cls = getattr(module, "QuantLinear", None)
    if cls is None:
        return
    key = f"{module.__name__}.QuantLinear.__init__"
    if not _already(key):
        orig_init = cls.__init__

        @functools.wraps(orig_init)
        def wrapped_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            owner = getattr(self, "name", None)
            if getattr(self, "weight_quantizer", None) is not None:
                self.weight_quantizer._qsp_owner = owner
                self.weight_quantizer._qsp_kind = "weight"
            if getattr(self, "act_quantizer", None) is not None:
                self.act_quantizer._qsp_owner = owner
                self.act_quantizer._qsp_kind = "activation"
            _emit(
                "masquant_quantlinear_init",
                project="MASQuant",
                module_name=module.__name__,
                owner=owner,
                layer_index=getattr(self, "layer_index", None),
                mode=getattr(self, "mode", None),
                inference_mode=getattr(self, "inference_mode", None),
                weight=_tensor_meta(getattr(self, "weight", None)),
                bias=_tensor_meta(getattr(self, "bias", None)),
                all_in_one_smooth_scale=_tensor_meta(getattr(self, "all_in_one_smooth_scale", None)),
                text_smooth_scale=_tensor_meta(getattr(self, "text_smooth_scale", None)),
                vision_smooth_scale=_tensor_meta(getattr(self, "vision_smooth_scale", None)),
                audio_smooth_scale=_tensor_meta(getattr(self, "audio_smooth_scale", None)),
            )

        cls.__init__ = wrapped_init

    for method_name in ("forward_mas_train", "forward_mas_infer"):
        key = f"{module.__name__}.QuantLinear.{method_name}"
        if _already(key) or not hasattr(cls, method_name):
            continue
        orig_method = getattr(cls, method_name)

        @functools.wraps(orig_method)
        def wrapped_forward(self, input, multi_modal_mask=None, _orig=orig_method, _method=method_name):
            mask_meta = None
            if multi_modal_mask is not None:
                mask_meta = [_tensor_meta(mask) for mask in multi_modal_mask]
            weight_schedule = _masquant_schedule("weight", method=_method, mode=getattr(self, "mode", None))
            activation_schedule = _masquant_schedule("activation", method=_method, mode=getattr(self, "mode", None))
            _emit(
                "masquant_quantlinear_forward",
                project="MASQuant",
                module_name=module.__name__,
                owner=getattr(self, "name", None),
                method=_method,
                mode=getattr(self, "mode", None),
                inference_mode=getattr(self, "inference_mode", None),
                use_weight_quant=bool(getattr(self, "use_weight_quant", False)),
                use_act_quant=bool(getattr(self, "use_act_quant", False)),
                input=_tensor_meta(input),
                weight=_tensor_meta(getattr(self, "weight", None)),
                all_in_one_smooth_scale=_tensor_meta(getattr(self, "all_in_one_smooth_scale", None)),
                text_smooth_scale=_tensor_meta(getattr(self, "text_smooth_scale", None)),
                vision_smooth_scale=_tensor_meta(getattr(self, "vision_smooth_scale", None)),
                audio_smooth_scale=_tensor_meta(getattr(self, "audio_smooth_scale", None)),
                smooth_scale_shape=_shape(getattr(self, "text_smooth_scale", None)),
                smooth_scale_dtype=_dtype(getattr(self, "text_smooth_scale", None)),
                weight_quant_schedule=weight_schedule if bool(getattr(self, "use_weight_quant", False)) else "not_quantized",
                activation_quant_schedule=activation_schedule
                if bool(getattr(self, "use_act_quant", False)) and not bool(getattr(self, "disable_input_quant", False))
                else "not_quantized",
                multi_modal_mask=mask_meta,
                split_logic="masked_audio_image_text_linears"
                if getattr(self, "inference_mode", None) == "split_scales"
                else "single_merged_scale_linear",
            )
            return _orig(self, input, multi_modal_mask=multi_modal_mask)

        setattr(cls, method_name, wrapped_forward)


def _assign_mquant_owner(name: str, wrapper: Any) -> None:
    try:
        wrapper._qsp_name = name
        if getattr(wrapper, "quantizer", None) is not None:
            wrapper.quantizer._qsp_owner = name
            wrapper.quantizer._qsp_kind = "activation"
        if getattr(wrapper, "out_quantizer", None) is not None:
            wrapper.out_quantizer._qsp_owner = name + ".output"
            wrapper.out_quantizer._qsp_kind = "activation_output"
        if getattr(wrapper, "module", None) is not None:
            wrapper.module._qsp_name = name
    except Exception:
        pass


def _patch_mquant_quant_utils(module) -> None:
    act_cls = getattr(module, "ActQuantizer", None)
    wrapper_cls = getattr(module, "ActQuantWrapper", None)
    weight_cls = getattr(module, "WeightQuantizer", None)

    if wrapper_cls is not None:
        key = f"{module.__name__}.ActQuantWrapper.forward"
        if not _already(key):
            orig_forward = wrapper_cls.forward

            @functools.wraps(orig_forward)
            def wrapped_forward(self, x, _orig=orig_forward):
                _emit(
                "mquant_act_wrapper_forward",
                project="MQuant",
                module_name=module.__name__,
                owner=getattr(self, "_qsp_name", None),
                    input=_tensor_meta(x),
                    weight=_tensor_meta(getattr(getattr(self, "module", None), "weight", None)),
                    online_full_had=bool(getattr(self, "online_full_had", False)),
                    online_partial_had=bool(getattr(self, "online_partial_had", False)),
                    had_K=_tensor_meta(getattr(self, "had_K", None)),
                    K=getattr(self, "K", None),
                    fp32_had=bool(getattr(self, "fp32_had", False)),
                split=bool(getattr(self, "split", False)),
                quantizer_static=bool(getattr(getattr(self, "quantizer", None), "static", False)),
                quantizer_bits=getattr(getattr(self, "quantizer", None), "bits", None),
                quantizer_sym=getattr(getattr(self, "quantizer", None), "sym", None),
                weight_quant_schedule=_mquant_weight_schedule(),
                activation_quant_schedule=_mquant_activation_schedule(
                    bool(getattr(getattr(self, "quantizer", None), "static", False)),
                    quant=bool(getattr(getattr(self, "quantizer", None), "quant", False)),
                    calibrate=bool(getattr(getattr(self, "quantizer", None), "calibrate", False)),
                ),
            )
                return _orig(self, x)

            wrapper_cls.forward = wrapped_forward

    if hasattr(module, "find_qlayers"):
        key = f"{module.__name__}.find_qlayers"
        if not _already(key):
            orig_find = module.find_qlayers

            @functools.wraps(orig_find)
            def wrapped_find(*args, _orig=orig_find, **kwargs):
                result = _orig(*args, **kwargs)
                for name, item in (result or {}).items():
                    _assign_mquant_owner(name, item)
                return result

            module.find_qlayers = wrapped_find

    if act_cls is not None:
        key = f"{module.__name__}.ActQuantizer.configure"
        if not _already(key):
            orig_configure = act_cls.configure

            @functools.wraps(orig_configure)
            def wrapped_configure(self, *args, _orig=orig_configure, **kwargs):
                out = _orig(self, *args, **kwargs)
                _emit(
                    "mquant_act_quantizer_configure",
                    project="MQuant",
                    module_name=module.__name__,
                    owner=getattr(self, "_qsp_owner", None),
                    quantizer_kind=getattr(self, "_qsp_kind", "activation"),
                    bits=int(getattr(self, "bits", -1)),
                    n_bits=int(getattr(self, "bits", -1)),
                    groupsize=getattr(self, "groupsize", None),
                    group_size=getattr(self, "groupsize", None),
                    symmetric=bool(getattr(self, "sym", False)),
                    static=bool(getattr(self, "static", False)),
                    act_per_tensor=bool(getattr(self, "act_per_tensor", False)),
                    quant_schedule=_mquant_activation_schedule(bool(getattr(self, "static", False))),
                    activation_quant_schedule=_mquant_activation_schedule(bool(getattr(self, "static", False))),
                    quant_mode="signed_symmetric" if getattr(self, "sym", False) else "asymmetric_affine_minmax",
                )
                return out

            act_cls.configure = wrapped_configure

        key = f"{module.__name__}.ActQuantizer.find_params"
        if not _already(key):
            orig_find_params = act_cls.find_params

            @functools.wraps(orig_find_params)
            def wrapped_find_params(self, x, _orig=orig_find_params):
                out = _orig(self, x)
                if getattr(self, "act_per_tensor", False):
                    granularity = "per_tensor"
                elif getattr(self, "groupsize", -1) and getattr(self, "groupsize", -1) > 0:
                    granularity = f"per_token_group_{getattr(self, 'groupsize')}"
                else:
                    granularity = "per_token_expanded_to_input_shape"
                schedule = _mquant_activation_schedule(bool(getattr(self, "static", False)))
                _emit(
                    "mquant_act_quantizer_find_params",
                    project="MQuant",
                    module_name=module.__name__,
                    owner=getattr(self, "_qsp_owner", None),
                    quantizer_kind=getattr(self, "_qsp_kind", "activation"),
                    input=_tensor_meta(x),
                    scale=_tensor_meta(getattr(self, "scale", None)),
                    zero=_tensor_meta(getattr(self, "zero", None)),
                    scale_shape=_shape(getattr(self, "scale", None)),
                    zero_shape=_shape(getattr(self, "zero", None)),
                    scale_dtype=_dtype(getattr(self, "scale", None)),
                    zero_dtype=_dtype(getattr(self, "zero", None)),
                    bits=int(getattr(self, "bits", -1)),
                    n_bits=int(getattr(self, "bits", -1)),
                    groupsize=getattr(self, "groupsize", None),
                    group_size=getattr(self, "groupsize", None),
                    symmetric=bool(getattr(self, "sym", False)),
                    static=bool(getattr(self, "static", False)),
                    act_per_tensor=bool(getattr(self, "act_per_tensor", False)),
                    granularity=granularity,
                    quant_schedule=schedule,
                    activation_quant_schedule=schedule,
                    quant_mode="signed_symmetric" if getattr(self, "sym", False) else "asymmetric_affine_minmax",
                )
                return out

            act_cls.find_params = wrapped_find_params

        key = f"{module.__name__}.ActQuantizer.forward"
        if not _already(key):
            orig_forward = act_cls.forward

            @functools.wraps(orig_forward)
            def wrapped_forward(self, x, _orig=orig_forward):
                out = _orig(self, x)
                static_quantizer = getattr(self, "quantizer", None)
                static_scale = getattr(static_quantizer, "scale", None) if static_quantizer is not None else None
                static_zero = getattr(static_quantizer, "zero_point", None) if static_quantizer is not None else None
                observer = getattr(static_quantizer, "observer", None) if static_quantizer is not None else None
                if bool(getattr(self, "static", False)):
                    scale = static_scale
                    zero = static_zero
                    granularity = "static_layer_wise_or_observer_defined"
                else:
                    scale = getattr(self, "scale", None)
                    zero = getattr(self, "zero", None)
                    granularity = "per_tensor" if getattr(self, "act_per_tensor", False) else "per_token_expanded_to_input_shape"
                schedule = _mquant_activation_schedule(
                    bool(getattr(self, "static", False)),
                    calibrate=bool(getattr(self, "calibrate", False)),
                    quant=bool(getattr(self, "quant", False)),
                )
                _emit(
                    "mquant_act_quantizer_forward",
                    project="MQuant",
                    module_name=module.__name__,
                    owner=getattr(self, "_qsp_owner", None),
                    quantizer_kind=getattr(self, "_qsp_kind", "activation"),
                    input=_tensor_meta(x),
                    output=_tensor_meta(out),
                    scale=_tensor_meta(scale),
                    zero=_tensor_meta(zero),
                    observer_max=_tensor_meta(getattr(observer, "max_val", None)),
                    observer_min=_tensor_meta(getattr(observer, "min_val", None)),
                    scale_shape=_shape(scale),
                    zero_shape=_shape(zero),
                    scale_dtype=_dtype(scale),
                    zero_dtype=_dtype(zero),
                    bits=int(getattr(self, "bits", -1)),
                    n_bits=int(getattr(self, "bits", -1)),
                    groupsize=getattr(self, "groupsize", None),
                    group_size=getattr(self, "groupsize", None),
                    symmetric=bool(getattr(self, "sym", False)),
                    static=bool(getattr(self, "static", False)),
                    calibrate=bool(getattr(self, "calibrate", False)),
                    last_calibrate=bool(getattr(self, "last_calibrate", False)),
                    quant=bool(getattr(self, "quant", False)),
                    act_per_tensor=bool(getattr(self, "act_per_tensor", False)),
                    granularity=granularity,
                    quant_schedule=schedule,
                    activation_quant_schedule=schedule,
                    quant_mode="signed_symmetric" if getattr(self, "sym", False) else "asymmetric_affine_minmax",
                )
                return out

            act_cls.forward = wrapped_forward

    if weight_cls is not None:
        key = f"{module.__name__}.WeightQuantizer.configure"
        if not _already(key):
            orig_configure = weight_cls.configure

            @functools.wraps(orig_configure)
            def wrapped_configure(self, *args, _orig=orig_configure, **kwargs):
                out = _orig(self, *args, **kwargs)
                _emit(
                    "mquant_weight_quantizer_configure",
                    project="MQuant",
                    module_name=module.__name__,
                    owner=getattr(self, "_qsp_owner", None),
                    quantizer_kind="weight",
                    bits=int(getattr(self, "bits", -1)),
                    n_bits=int(getattr(self, "bits", -1)),
                    perchannel=bool(getattr(self, "perchannel", False)),
                    symmetric=bool(getattr(self, "sym", False)),
                    quant_schedule=_mquant_weight_schedule(),
                    weight_quant_schedule=_mquant_weight_schedule(),
                    quant_mode="signed_symmetric" if getattr(self, "sym", False) else "asymmetric_affine_minmax",
                )
                return out

            weight_cls.configure = wrapped_configure

        key = f"{module.__name__}.WeightQuantizer.find_params"
        if not _already(key):
            orig_find_params = weight_cls.find_params

            @functools.wraps(orig_find_params)
            def wrapped_find_params(self, x, _orig=orig_find_params):
                out = _orig(self, x)
                granularity = "per_output_channel" if getattr(self, "perchannel", False) else "per_tensor"
                _emit(
                    "mquant_weight_quantizer_find_params",
                    project="MQuant",
                    module_name=module.__name__,
                    owner=getattr(self, "_qsp_owner", None),
                    quantizer_kind="weight",
                    input=_tensor_meta(x),
                    scale=_tensor_meta(getattr(self, "scale", None)),
                    zero=_tensor_meta(getattr(self, "zero", None)),
                    scale_shape=_shape(getattr(self, "scale", None)),
                    zero_shape=_shape(getattr(self, "zero", None)),
                    scale_dtype=_dtype(getattr(self, "scale", None)),
                    zero_dtype=_dtype(getattr(self, "zero", None)),
                    bits=int(getattr(self, "bits", -1)),
                    n_bits=int(getattr(self, "bits", -1)),
                    perchannel=bool(getattr(self, "perchannel", False)),
                    symmetric=bool(getattr(self, "sym", False)),
                    granularity=granularity,
                    quant_schedule=_mquant_weight_schedule(),
                    weight_quant_schedule=_mquant_weight_schedule(),
                    quant_mode="signed_symmetric" if getattr(self, "sym", False) else "asymmetric_affine_minmax",
                )
                return out

            weight_cls.find_params = wrapped_find_params


def _patch_mquant_gptq_utils(module) -> None:
    for class_name in ("GPTQ", "GPTQConv"):
        cls = getattr(module, class_name, None)
        if cls is None:
            continue
        key = f"{module.__name__}.{class_name}.__init__"
        if not _already(key):
            orig_init = cls.__init__

            @functools.wraps(orig_init)
            def wrapped_init(self, layer, _orig=orig_init, _class_name=class_name):
                _orig(self, layer)
                self._qsp_owner = getattr(layer, "_qsp_name", None)
                _emit(
                    "mquant_gptq_init",
                    project="MQuant",
                    module_name=module.__name__,
                    owner=getattr(self, "_qsp_owner", None),
                    gptq_class=_class_name,
                    weight=_tensor_meta(getattr(layer, "weight", None)),
                    rows=getattr(self, "rows", None),
                    columns=getattr(self, "columns", None),
                    weight_quant_schedule=_mquant_weight_schedule(),
                )

            cls.__init__ = wrapped_init

        key = f"{module.__name__}.{class_name}.fasterquant"
        if _already(key) or not hasattr(cls, "fasterquant"):
            continue
        orig_fasterquant = cls.fasterquant

        @functools.wraps(orig_fasterquant)
        def wrapped_fasterquant(self, *args, _orig=orig_fasterquant, _class_name=class_name, **kwargs):
            if getattr(self, "quantizer", None) is not None:
                self.quantizer._qsp_owner = getattr(self, "_qsp_owner", None)
                self.quantizer._qsp_kind = "weight"
            _emit(
                "mquant_gptq_fasterquant_start",
                project="MQuant",
                module_name=module.__name__,
                owner=getattr(self, "_qsp_owner", None),
                gptq_class=_class_name,
                rows=getattr(self, "rows", None),
                columns=getattr(self, "columns", None),
                args=list(args),
                kwargs=kwargs,
                weight_quant_schedule=_mquant_weight_schedule(),
            )
            out = _orig(self, *args, **kwargs)
            quantizer = getattr(self, "quantizer", None)
            _emit(
                "mquant_gptq_fasterquant_done",
                project="MQuant",
                module_name=module.__name__,
                owner=getattr(self, "_qsp_owner", None),
                gptq_class=_class_name,
                scale=_tensor_meta(getattr(quantizer, "scale", None)),
                zero=_tensor_meta(getattr(quantizer, "zero", None)),
                scale_shape=_shape(getattr(quantizer, "scale", None)),
                zero_shape=_shape(getattr(quantizer, "zero", None)),
                bits=getattr(quantizer, "bits", None),
                n_bits=getattr(quantizer, "bits", None),
                perchannel=getattr(quantizer, "perchannel", None),
                symmetric=getattr(quantizer, "sym", None),
                weight_quant_schedule=_mquant_weight_schedule(),
            )
            return out

        cls.fasterquant = wrapped_fasterquant


def _patch_mquant_uniform_quantizer(module) -> None:
    cls = getattr(module, "UniformQuantizer", None)
    if cls is None:
        return
    key = f"{module.__name__}.UniformQuantizer.update_quantization_params"
    if _already(key):
        return
    orig = cls.update_quantization_params

    @functools.wraps(orig)
    def wrapped_update(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        _emit(
            "mquant_static_uniform_update_quant_params",
            project="MQuant",
            module_name=module.__name__,
            module_type=getattr(self, "module_type", None),
            bit_type=getattr(getattr(self, "bit_type", None), "name", None),
            scale=_tensor_meta(getattr(self, "scale", None)),
            zero=_tensor_meta(getattr(self, "zero_point", None)),
            scale_shape=_shape(getattr(self, "scale", None)),
            zero_shape=_shape(getattr(self, "zero_point", None)),
            scale_dtype=_dtype(getattr(self, "scale", None)),
            zero_dtype=_dtype(getattr(self, "zero_point", None)),
            observer_max=_tensor_meta(getattr(getattr(self, "observer", None), "max_val", None)),
            observer_min=_tensor_meta(getattr(getattr(self, "observer", None), "min_val", None)),
            calibration_mode=getattr(getattr(self, "observer", None), "calibration_mode", None),
            quant_schedule="static_calibrated",
            activation_quant_schedule="static_calibrated",
        )
        return out

    cls.update_quantization_params = wrapped_update
