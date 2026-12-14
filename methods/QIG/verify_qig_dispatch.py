#!/usr/bin/env python3
import inspect
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from qmllm.calibration.tensor_utils import merge_prompt_batches
import qmllm.methods.qig.entry as qig_entry_module
import qmllm.methods.qig.quantize.pre_quant as qig_pre_quant_module
import qmllm.quantization.quant_wrapper as quant_wrapper_module


class DummyProcessModel:
    def __init__(self):
        self.device_transitions = []

    def to_cpu(self):
        self.device_transitions.append("cpu")

    def to_cuda(self):
        self.device_transitions.append("cuda")


def make_calibration_batch(batch_size, sequence_length, value):
    inputs = {
        "inputs_embeds": torch.full(
            (batch_size, sequence_length, 4), value, dtype=torch.float32
        )
    }
    kwargs = {
        "labels": torch.full(
            (batch_size, sequence_length), int(value), dtype=torch.long
        ),
        "attention_mask": torch.ones(
            batch_size, sequence_length, dtype=torch.bool
        ),
    }
    return inputs, kwargs


def main():
    qig_root = Path(__file__).resolve().parent
    expected_root = qig_root / "qmllm"

    source_paths = {
        "quant_wrapper": Path(inspect.getsourcefile(quant_wrapper_module.qwrapper)).resolve(),
        "qig_entry": Path(inspect.getsourcefile(qig_entry_module.qig_entry)).resolve(),
        "run_qig_module": Path(qig_pre_quant_module.__file__).resolve(),
        "calibration": Path(inspect.getsourcefile(merge_prompt_batches)).resolve(),
    }
    for name, source_path in source_paths.items():
        if expected_root not in source_path.parents:
            raise RuntimeError(f"{name} was loaded outside QIG: {source_path}")

    first = make_calibration_batch(batch_size=1, sequence_length=3, value=1)
    second = make_calibration_batch(batch_size=1, sequence_length=5, value=2)
    prompt_inputs, prompt_kwargs = merge_prompt_batches(first, second)
    if prompt_inputs["inputs_embeds"].shape != (2, 5, 4):
        raise RuntimeError("QIG calibration batch merge produced an unexpected shape")
    if prompt_kwargs["labels"].shape != (2, 5):
        raise RuntimeError("QIG calibration labels produced an unexpected shape")

    dispatch_record = {}

    def recording_run_qig(model, inputs, kwargs, **quantization_options):
        dispatch_record["model"] = model
        dispatch_record["inputs_shape"] = tuple(inputs["inputs_embeds"].shape)
        dispatch_record["kwargs_shape"] = tuple(kwargs["labels"].shape)
        dispatch_record["options"] = quantization_options
        return {"verification": "qig_run_path_reached"}

    model = DummyProcessModel()
    args = SimpleNamespace(
        method="qig",
        run_process=True,
        pseudo_quant=False,
        w_bit=4,
        a_bit=8,
        w_group=128,
        reweight=True,
        distort=True,
        loss_mode="mae",
    )

    original_run_qig = qig_entry_module.run_qig
    try:
        qig_entry_module.run_qig = recording_run_qig
        with tempfile.TemporaryDirectory(prefix="qig_dispatch_") as temp_dir:
            args.scale_path = str(Path(temp_dir) / "scale.pt")
            returned_model = quant_wrapper_module.qwrapper(
                model, prompt_inputs, prompt_kwargs, args
            )
            saved_scale = torch.load(
                args.scale_path, map_location="cpu", weights_only=True
            )
    finally:
        qig_entry_module.run_qig = original_run_qig

    if returned_model is not model:
        raise RuntimeError("QIG wrapper did not return the supplied process model")
    if dispatch_record.get("model") is not model:
        raise RuntimeError("qwrapper did not dispatch to QIG run_qig")
    if saved_scale != {"verification": "qig_run_path_reached"}:
        raise RuntimeError("QIG entry did not save the run_qig result")
    if model.device_transitions != ["cpu", "cuda"]:
        raise RuntimeError(f"Unexpected model transitions: {model.device_transitions}")

    print(f"python: {sys.executable}")
    for name, source_path in source_paths.items():
        print(f"{name}: {source_path}")
    print(f"calibration inputs: {dispatch_record['inputs_shape']}")
    print(f"calibration kwargs: {dispatch_record['kwargs_shape']}")
    print(f"quantization options: {dispatch_record['options']}")
    print("PASS: MBQ environment dispatched through QIG qmllm logic")


if __name__ == "__main__":
    main()
