"""Qwen3-VL deployment runtimes and standalone measurement analysis."""
__all__ = ["apply_method_scales", "scale_file_fingerprint", "install_fused_bf16_runtime",
           "install_quantized_runtime", "reset_runtime_stats", "runtime_stats", "validate_runtime_coverage"]

def __getattr__(name):
    if name in ("apply_method_scales", "scale_file_fingerprint"):
        from . import methods
        return getattr(methods,name)
    if name in __all__:
        from . import runtime
        return getattr(runtime,name)
    raise AttributeError(name)
