"""Load processing adapters when a model family is selected."""
import importlib
import os
from qmllm.utils.registry import MODEL_REGISTRY

_MODULES = {'internvl2': 'internvl2', 'internvl3': 'internvl3', 'internvl3_5': 'internvl3', 'llava_onevision': 'llava_onevision', 'llava': 'llava_v15', 'qwen2_vl': 'qwen2_vl', 'qwen3_vl': 'qwen3_vl', 'vila': 'vila', 'qwen2_5_vl': 'qwen2_5_vl'}


def get_process_model(model_name):
    if model_name not in MODEL_REGISTRY:
        if model_name not in _MODULES:
            raise ValueError(f"Unknown processing adapter: {model_name}")
        importlib.import_module("qmllm.models." + _MODULES[model_name])
    return MODEL_REGISTRY[model_name]
