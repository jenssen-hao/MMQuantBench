from pathlib import Path
import argparse
import gc
import datetime
import importlib
import json
import os
import sys
import traceback
import warnings
from functools import partial

import numpy as np
import torch
import yaml

warnings.simplefilter("ignore", category=DeprecationWarning)

from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from loguru import logger as eval_logger

from lmms_eval import evaluator, utils
from lmms_eval.models import get_model
from lmms_eval.evaluator import request_caching_arg_to_dict
from lmms_eval.loggers import EvaluationTracker, WandbLogger
from lmms_eval.tasks import TaskManager
from lmms_eval.utils import make_table, simple_parse_args_string



def _int_or_none_list_arg_type(min_len, max_len, defaults, value, split_char=","):
    def parse_value(item):
        item = item.strip().lower()
        if item == "none":
            return None
        try:
            return int(item)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{item} is not an integer or None")

    items = [parse_value(v) for v in value.split(split_char)]
    num_items = len(items)
    if num_items == 1:
        items = items * max_len
    elif num_items < min_len or num_items > max_len:
        raise argparse.ArgumentTypeError(
            f"Argument requires {max_len} integers or None, separated by '{split_char}'"
        )
    elif num_items != max_len:
        print(
            f"Argument requires {max_len} integers or None, separated by '{split_char}'. "
            "Missing values will be filled with defaults."
        )
        default_items = [parse_value(v) for v in defaults.split(split_char)]
        items.extend(default_items[num_items:])
    return items


def _handle_non_serializable(o):
    if isinstance(o, np.int64) or isinstance(o, np.int32):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def _parse_pretrained_from_model_args(model_args: str) -> str:
    parsed = simple_parse_args_string(model_args or "")
    pretrained = parsed.get("pretrained", "")
    if pretrained is None:
        return ""
    return str(pretrained).strip("\"'")


def _get_hf_model(lm):
    if hasattr(lm, "model"):
        return lm.model
    return lm._model


def _ensure_parent_dir(path: str):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _build_calibration_dataset(args):
    if args.calibration_json:
        if not args.calibration_image_root:
            raise ValueError("--calibration_image_root is required")
        from coco_calibration import CocoCalibrationDataset
        dataset = CocoCalibrationDataset(args.calibration_json, args.calibration_image_root)
    else:
        from vlmeval.dataset import build_dataset
        dataset = build_dataset(args.dataset_name)
    n = len(dataset.data)
    if min(args.nsamples, args.calib_num) < 1 or max(args.nsamples, args.calib_num) > n:
        raise ValueError(f"Calibration requires nsamples={args.nsamples}, calib_num={args.calib_num}; dataset has {n}")
    from calibration import select_indices
    gptq = select_indices(n,args.nsamples,"first_n")
    static = select_indices(n,args.calib_num)
    id_column = "index" if "index" in dataset.data else "id"
    def records(indices):
        return [{"row":i,"id":str(dataset.data.iloc[i][id_column])} for i in indices]
    if args.output_path:
        output = Path(args.output_path)
        output.mkdir(parents=True, exist_ok=True)
        manifest = {"dataset":Path(args.calibration_json).name if args.calibration_json else args.dataset_name,"dataset_rows":n,"algorithm_seed":args.mquant_seed,
                    "gptq":{"selection":"first_n","samples":records(gptq)},
                    "static_activation":{"selection":"floor_linspace","samples":records(static)},
                    "shared_rows":sorted(set(gptq)&set(static)),"unique_rows":len(set(gptq)|set(static))}
        (output / "calibration_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return dataset


def _first_real_device(module: torch.nn.Module) -> torch.device:
    for tensor in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True)):
        if tensor is not None and tensor.device.type != "meta":
            return tensor.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _media_url(path_or_obj):
    if not isinstance(path_or_obj, str):
        return path_or_obj
    prefixes = ("http://", "https://", "file://", "data:image;", "data:video;")
    if path_or_obj.startswith(prefixes):
        return path_or_obj
    if os.path.exists(path_or_obj):
        return "file://" + os.path.abspath(path_or_obj)
    return path_or_obj


def _media_path(path_or_obj):
    if not isinstance(path_or_obj, str):
        return path_or_obj
    if path_or_obj.startswith("file://"):
        return path_or_obj[len("file://"):]
    return path_or_obj


class _MQuantQwen3VLAdapter:
    """Small adapter from lmms-eval's Qwen3-VL wrapper to MQuant's calibration API."""

    def __init__(self, lm, max_new_tokens=2048):
        self.lm = lm
        self.model = _get_hf_model(lm)
        self.processor = getattr(lm, "processor", None)
        if self.processor is None:
            raise ValueError("MQuant Qwen3-VL calibration requires lm.processor.")
        self.tokenizer = getattr(lm, "_tokenizer", getattr(self.processor, "tokenizer", None))
        self.system_prompt = getattr(lm, "system_prompt", None)
        self.min_pixels = getattr(lm, "min_pixels", None)
        self.max_pixels = getattr(lm, "max_pixels", None)
        self.generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }
        self.dump_image = None

    def set_dump_image(self, dump_image):
        self.dump_image = dump_image

    def use_custom_prompt(self, dataset_name):
        return False

    def _prepare_content(self, inputs):
        content = []
        for item in inputs:
            item_type = item["type"]
            value = item["value"]
            if item_type == "image":
                prepared = {"type": "image", "image": _media_url(value)}
                if self.min_pixels is not None:
                    prepared["min_pixels"] = self.min_pixels
                if self.max_pixels is not None:
                    prepared["max_pixels"] = self.max_pixels
            elif item_type == "video":
                prepared = {"type": "video", "video": _media_url(value)}
            elif item_type == "text":
                prepared = {"type": "text", "text": value}
            else:
                raise ValueError(f"Invalid calibration message item: {item}")
            content.append(prepared)
        return content

    def _input_device(self):
        device_map = getattr(self.lm, "device_map", None)
        if device_map == "auto" and torch.cuda.is_available():
            return torch.device("cuda")
        device = getattr(self.lm, "device", None)
        if device is not None:
            return torch.device(device)
        return _first_real_device(self.model)

    @torch.no_grad()
    def generate(self, message, dataset=None):
        from qwen_vl_utils import process_vision_info

        conversation = []
        if self.system_prompt is not None:
            conversation.append({"role": "system", "content": self.system_prompt})
        conversation.append({"role": "user", "content": self._prepare_content(message)})
        batch_messages = [conversation]

        text = self.processor.apply_chat_template(
            batch_messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = process_vision_info(batch_messages)
        inputs = self.processor(
            text=text,
            images=images,
            videos=videos,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._input_device())

        generated_ids = self.model.generate(**inputs, **self.generate_kwargs)
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        if self.tokenizer is None:
            return ""
        return self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]


class _MQuantInternVL3Adapter:
    """Adapter from lmms-eval's InternVL3/3.5 wrapper to MQuant calibration."""

    def __init__(self, lm, max_new_tokens=2048):
        self.lm = lm
        self.model = _get_hf_model(lm)
        self.tokenizer = getattr(lm, "_tokenizer", getattr(lm, "tokenizer", None))
        if self.tokenizer is None:
            raise ValueError("MQuant InternVL3 calibration requires lm tokenizer.")
        self.max_num = int(getattr(lm, "max_num", 12))
        self.total_max_num = int(getattr(lm, "total_max_num", 64))
        self.num_frame = int(getattr(lm, "num_frame", 32))
        self.modality = getattr(lm, "modality", "image")
        self.kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
        }
        self.dump_image = None

    def set_dump_image(self, dump_image):
        self.dump_image = dump_image

    def use_custom_prompt(self, dataset_name):
        return False

    def _input_device(self):
        device = getattr(self.lm, "device", None)
        if device is not None:
            return torch.device(device)
        return _first_real_device(self.model)

    def _model_dtype(self):
        dtype = getattr(self.model, "dtype", None)
        if dtype is not None:
            return dtype
        for param in self.model.parameters():
            return param.dtype
        return torch.bfloat16

    def _load_images(self, images):
        from PIL import Image
        from lmms_eval.models.simple.internvl3 import load_image as internvl3_load_image

        if not images:
            return None, []

        image_num = len(images)
        max_num = max(1, min(self.max_num, self.total_max_num // image_num))
        pixel_values_list = []
        for image in images:
            image = _media_path(image)
            if isinstance(image, str):
                with Image.open(image) as pil_image:
                    image = pil_image.convert("RGB")
                    pixel_values = internvl3_load_image(image, max_num=max_num)
            else:
                pixel_values = internvl3_load_image(image, max_num=max_num)
            pixel_values_list.append(
                pixel_values.to(dtype=self._model_dtype(), device=self._input_device())
            )
        return torch.cat(pixel_values_list, dim=0), [v.size(0) for v in pixel_values_list]

    def _load_video(self, video):
        from lmms_eval.models.simple.internvl3 import load_video as internvl3_load_video

        max_num = max(1, min(self.max_num, self.total_max_num // self.num_frame))
        pixel_values, num_patches_list = internvl3_load_video(
            _media_path(video), num_segments=self.num_frame, max_num=max_num
        )
        return (
            pixel_values.to(dtype=self._model_dtype(), device=self._input_device()),
            num_patches_list,
        )

    def _prepare_image_question(self, message, image_num):
        text = "\n".join(x["value"] for x in message if x["type"] == "text")
        if image_num == 1:
            return "<image>\n" + text

        prompt = ""
        image_idx = 1
        for item in message:
            if item["type"] == "text":
                prompt += item["value"]
            elif item["type"] == "image":
                prompt += f"<image-{image_idx}>"
                image_idx += 1
        image_prefix = " ".join(
            f"<image-{idx + 1}>: <image>" for idx in range(image_num)
        )
        return image_prefix + "\n" + prompt

    @torch.no_grad()
    def generate(self, message, dataset=None):
        images = [x["value"] for x in message if x["type"] == "image"]
        videos = [x["value"] for x in message if x["type"] == "video"]

        if videos:
            if len(videos) != 1:
                raise ValueError("InternVL3 calibration currently supports one video per sample.")
            pixel_values, num_patches_list = self._load_video(videos[0])
            video_prefix = "".join(
                f"Frame{idx + 1}: <image>\n" for idx in range(len(num_patches_list))
            )
            question = video_prefix + "\n".join(
                x["value"] for x in message if x["type"] == "text"
            )
        elif images:
            pixel_values, num_patches_list = self._load_images(images)
            question = self._prepare_image_question(message, len(images))
        else:
            pixel_values, num_patches_list = None, []
            question = "\n".join(x["value"] for x in message if x["type"] == "text")

        response, _ = self.model.chat(
            self.tokenizer,
            pixel_values=pixel_values,
            question=question,
            generation_config=dict(self.kwargs),
            num_patches_list=num_patches_list,
            history=None,
            return_history=True,
            verbose=False,
        )
        return response


def _get_qwen3_text_model(wrapper):
    base_model = wrapper.model.model
    if hasattr(base_model, "language_model"):
        return base_model.language_model
    return base_model.model


def _setup_online_internvl_hadamard(wrapper, args):
    import functools
    from fake_quant import hadamard_utils, quant_utils, utils as mquant_utils

    if args.online_llm_hadamard and args.rotate_llm:
        llm_config = wrapper.model.config.llm_config
        eval_logger.info("Adding online InternVL3 LLM Hadamard rotation.")
        qlayers = quant_utils.find_qlayers(
            wrapper.model.language_model, layers=[quant_utils.ActQuantWrapper]
        )
        for name, qlayer in qlayers.items():
            if "mlp.down_proj" not in name:
                continue
            had_K, K = hadamard_utils.get_hadK(llm_config.intermediate_size)
            qlayer.online_full_had = True
            qlayer.had_K = had_K
            qlayer.K = K
            qlayer.fp32_had = args.fp32_had
            qlayer.split = args.llm_split
            if args.llm_split:
                qlayer.split_weights()
            if getattr(llm_config, "need_pad", False):
                hook = functools.partial(
                    mquant_utils.revise_down_input,
                    new_size=llm_config.intermediate_size,
                )
                qlayer.register_forward_pre_hook(hook)

    if args.online_visual_hadamard and args.rotate_visual_clip:
        eval_logger.info("Adding online InternVL3 visual Hadamard rotation.")
        qlayers = quant_utils.find_qlayers(
            wrapper.model.vision_model, layers=[quant_utils.ActQuantWrapper]
        )
        for name, qlayer in qlayers.items():
            if "mlp.fc2" not in name:
                continue
            had_K, K = hadamard_utils.get_hadK(
                int(wrapper.model.config.vision_config.intermediate_size)
            )
            qlayer.online_full_had = True
            qlayer.had_K = had_K
            qlayer.K = K
            qlayer.fp32_had = args.fp32_had
            qlayer.split = args.visual_split
            if args.visual_split:
                qlayer.split_weights()


def _configure_internvl_activation_quantizers(wrapper, args):
    from fake_quant import quant_utils

    if args.visual_a_bits < 16 or args.visual_static:
        qlayers = quant_utils.find_qlayers(
            wrapper.model.vision_model, layers=[quant_utils.ActQuantWrapper]
        )
        qlayers.update(
            quant_utils.find_qlayers(
                wrapper.model.mlp1, layers=[quant_utils.ActQuantWrapper]
            )
        )
        for name, qlayer in qlayers.items():
            if any(p_name in name for p_name in args.skip_names):
                continue
            qlayer.quantizer.configure(
                bits=args.visual_a_bits,
                groupsize=args.a_groupsize,
                sym=not args.a_asym,
                clip_ratio=args.a_clip_ratio,
                act_per_tensor=args.act_per_tensor,
                static=args.visual_static,
                observer_type="minmax",
            )

    if args.llm_a_bits < 16 or args.llm_static:
        qlayers = quant_utils.find_qlayers(
            wrapper.model.language_model, layers=[quant_utils.ActQuantWrapper]
        )
        for name, qlayer in qlayers.items():
            if any(p_name in name for p_name in args.skip_names):
                continue
            qlayer.quantizer.configure(
                bits=args.llm_a_bits,
                groupsize=args.a_groupsize,
                sym=not args.a_asym,
                clip_ratio=args.a_clip_ratio,
                act_per_tensor=args.act_per_tensor,
                static=args.llm_static,
                observer_type="minmax",
            )


def _maybe_untie_internvl_lm_head(model):
    llm_config = model.config.llm_config
    if not getattr(llm_config, "tie_word_embeddings", False):
        return

    new_output_weight = model.language_model.model.embed_tokens.weight.clone().detach()
    new_head = torch.nn.Linear(
        in_features=new_output_weight.shape[1],
        out_features=new_output_weight.shape[0],
        bias=False,
    ).to(model.language_model.lm_head.weight.device).to(model.language_model.lm_head.weight.dtype)
    with torch.no_grad():
        new_head.weight.copy_(new_output_weight)
    model.language_model.set_output_embeddings(new_head)


def _apply_mquant_internvl3(lm, args):
    from fake_quant import quant_utils
    from fake_quant import utils as mquant_utils
    from fake_quant.gptq.internvl3_gptq_plus import internvl3_rtn_gptq_fwrd_plus
    from fake_quant.internvl3_rotation import (
        fuse_internvl3_layer_norms,
        rotate_internvl3_model,
    )

    if args.load_mquant_static:
        eval_logger.info(f"Loading static-calibrated MQuant model from {args.load_mquant_static}")
        old_model = getattr(lm, "_model", None)
        lm._model = None
        del old_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        lm._model = torch.load(args.load_mquant_static, weights_only=False).eval()
        if hasattr(lm, "_config"):
            lm._config = lm._model.config
        return

    if not args.quant:
        eval_logger.warning(
            "MQuant method selected without --quant; only rotation/fusion "
            "and optional static calibration will be applied."
        )
    if args.online_llm_hadamard and not args.rotate_llm:
        eval_logger.warning(
            "--online_llm_hadamard is enabled but --rotate_llm is disabled; "
            "online LLM Hadamard hooks will not be installed."
        )

    wrapper = _MQuantInternVL3Adapter(lm, max_new_tokens=args.mquant_max_new_tokens)
    _maybe_untie_internvl_lm_head(wrapper.model)
    quant_utils.fuse_internvl(wrapper)

    mquant_utils.seed_everything(args.mquant_seed)
    if not args.not_fuse_layer_norms:
        fuse_internvl3_layer_norms(wrapper, args)
    if args.rotate:
        rotate_internvl3_model(wrapper.model, args)

    if args.online_llm_hadamard and args.rotate_llm:
        args.quant_llm = True
    if args.online_visual_hadamard and args.rotate_visual_clip:
        args.quant_visual_clip = True

    if args.quant:
        quant_utils.internvl_add_act_qaunt(wrapper, args)
        _setup_online_internvl_hadamard(wrapper, args)

        if args.load_gptq:
            eval_logger.info(f"Loading MQuant GPTQ model from {args.load_gptq}")
            lm._model = torch.load(args.load_gptq, map_location="cpu", weights_only=False)
            wrapper.model = _get_hf_model(lm)
            if hasattr(lm, "_config"):
                lm._config = wrapper.model.config
        else:
            dataset = _build_calibration_dataset(args)
            wrapper.set_dump_image(getattr(dataset, "dump_image", None))
            eval_logger.info(
                f"Running InternVL3 MQuant GPTQ: dataset={args.dataset_name}, "
                f"nsamples={args.nsamples}, W{args.llm_w_bits}A{args.llm_a_bits}"
            )
            internvl3_rtn_gptq_fwrd_plus(
                wrapper, dataset, mquant_utils.DEV, args.dataset_name, args
            )
            if args.dump_gptq:
                _ensure_parent_dir(args.dump_gptq)
                torch.save(wrapper.model, args.dump_gptq)
                eval_logger.info(f"Dumped MQuant GPTQ model to {args.dump_gptq}")

        _configure_internvl_activation_quantizers(wrapper, args)

    if args.llm_static or args.visual_static:
        dataset = _build_calibration_dataset(args)
        wrapper.set_dump_image(getattr(dataset, "dump_image", None))
        eval_logger.info(
            f"Running InternVL3 MQuant static activation calibration: "
            f"dataset={args.dataset_name}, calib_num={args.calib_num}"
        )
        quant_utils.calib_vqa_plus(wrapper, args, dataset, args.calib_num)

    wrapper.model.eval()
    if args.dump_mquant_static:
        if not (args.llm_static or args.visual_static):
            eval_logger.warning(
                "--dump_mquant_static was set without --llm_static/--visual_static; "
                "dumping the final MQuant model anyway."
            )
        _ensure_parent_dir(args.dump_mquant_static)
        torch.save(wrapper.model, args.dump_mquant_static)
        eval_logger.info(f"Dumped static-calibrated MQuant model to {args.dump_mquant_static}")


def _setup_online_llm_hadamard(wrapper, args):
    if not (args.online_llm_hadamard and args.rotate_llm):
        return

    import functools
    from fake_quant import hadamard_utils, quant_utils, utils as mquant_utils

    eval_logger.info("Adding online LLM Hadamard rotation.")
    qlayers = quant_utils.find_qlayers(
        _get_qwen3_text_model(wrapper), layers=[quant_utils.ActQuantWrapper]
    )
    for name, qlayer in qlayers.items():
        if "mlp.down_proj" not in name:
            continue
        had_K, K = hadamard_utils.get_hadK(wrapper.model.config.intermediate_size)
        qlayer.online_full_had = True
        qlayer.had_K = had_K
        qlayer.K = K
        qlayer.fp32_had = args.fp32_had
        qlayer.split = args.llm_split
        if args.llm_split:
            qlayer.split_weights()
        if wrapper.model.config.need_pad:
            hook = functools.partial(
                mquant_utils.revise_down_input,
                new_size=wrapper.model.config.intermediate_size,
            )
            qlayer.register_forward_pre_hook(hook)


def _configure_activation_quantizers(wrapper, args):
    from fake_quant import quant_utils

    if args.visual_a_bits < 16 or args.visual_static:
        qlayers = quant_utils.find_qlayers(
            wrapper.model.visual, layers=[quant_utils.ActQuantWrapper]
        )
        for name, qlayer in qlayers.items():
            if any(p_name in name for p_name in args.skip_names):
                continue
            qlayer.quantizer.configure(
                bits=args.visual_a_bits,
                groupsize=args.a_groupsize,
                sym=not args.a_asym,
                clip_ratio=args.a_clip_ratio,
                act_per_tensor=args.act_per_tensor,
                static=args.visual_static,
                observer_type="minmax",
            )

    if args.llm_a_bits < 16 or args.llm_static:
        qlayers = quant_utils.find_qlayers(
            _get_qwen3_text_model(wrapper), layers=[quant_utils.ActQuantWrapper]
        )
        for name, qlayer in qlayers.items():
            if any(p_name in name for p_name in args.skip_names):
                continue
            qlayer.quantizer.configure(
                bits=args.llm_a_bits,
                groupsize=args.a_groupsize,
                sym=not args.a_asym,
                clip_ratio=args.a_clip_ratio,
                act_per_tensor=args.act_per_tensor,
                static=args.llm_static,
                observer_type="minmax",
            )


def apply_mquant(lm, args):
    _finalize_mquant_args(args)
    if args.method != "mquant":
        return

    model_path = _parse_pretrained_from_model_args(args.model_args)
    model_key = (args.model or "").lower()
    path_key = model_path.lower()
    if (
        model_key in {"internvl3", "internvl3_5"}
        or "internvl3" in path_key
        or "internvl3_5" in path_key
        or "internvl3.5" in path_key
    ):
        _apply_mquant_internvl3(lm, args)
        return

    if "qwen3-vl" not in model_path.lower():
        raise NotImplementedError(
            "This MQuant lmms-eval entry currently supports Qwen3-VL and InternVL3/3.5."
        )

    from fake_quant import gptq, quant_utils
    from fake_quant import utils as mquant_utils
    from fake_quant.qwen3vl_rotation import (
        fuse_qwen3vl_layer_norms,
        patch_qwen3_for_mquant_compat,
        rotate_qwen3vl_model,
    )

    if args.load_mquant_static:
        eval_logger.info(f"Loading static-calibrated MQuant model from {args.load_mquant_static}")
        old_model = getattr(lm, "_model", None)
        lm._model = None
        del old_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        loaded_model = torch.load(args.load_mquant_static, weights_only=False)
        patch_qwen3_for_mquant_compat(loaded_model)
        lm._model = loaded_model.eval()
        if hasattr(lm, "_config"):
            lm._config = lm._model.config
        return

    if not args.quant:
        eval_logger.warning(
            "MQuant method selected without --quant; only rotation/fusion "
            "and optional static calibration will be applied."
        )
    if args.online_llm_hadamard and not args.rotate_llm:
        eval_logger.warning(
            "--online_llm_hadamard is enabled but --rotate_llm is disabled; "
            "online LLM Hadamard hooks will not be installed."
        )

    wrapper = _MQuantQwen3VLAdapter(lm, max_new_tokens=args.mquant_max_new_tokens)
    patch_qwen3_for_mquant_compat(wrapper.model)

    if getattr(wrapper.model.config, "tie_word_embeddings", False):
        new_output_weight = wrapper.model.model.embed_tokens.weight.clone().detach()
        wrapper.model.lm_head = torch.nn.Linear(
            in_features=new_output_weight.shape[1],
            out_features=new_output_weight.shape[0],
            bias=False,
        ).to(wrapper.model.lm_head.weight.device).to(wrapper.model.lm_head.weight.dtype)
        with torch.no_grad():
            wrapper.model.lm_head.weight.copy_(new_output_weight)

    mquant_utils.seed_everything(args.mquant_seed)

    if not args.not_fuse_layer_norms:
        fuse_qwen3vl_layer_norms(wrapper, args)
    if args.rotate:
        rotate_qwen3vl_model(wrapper.model, args)

    if args.online_llm_hadamard and args.rotate_llm:
        args.quant_llm = True
    if args.online_visual_hadamard and args.rotate_visual_clip:
        args.quant_visual_clip = True

    if args.quant:
        quant_utils.qwen3vl_add_act_qaunt(wrapper, args)
        _setup_online_llm_hadamard(wrapper, args)

        if args.load_gptq:
            eval_logger.info(f"Loading MQuant GPTQ model from {args.load_gptq}")
            loaded_model = torch.load(args.load_gptq, map_location="cpu", weights_only=False)
            patch_qwen3_for_mquant_compat(loaded_model)
            lm._model = loaded_model
            wrapper.model = _get_hf_model(lm)
        else:
            dataset = _build_calibration_dataset(args)
            wrapper.set_dump_image(getattr(dataset, "dump_image", None))
            eval_logger.info(
                f"Running MQuant GPTQ: dataset={args.dataset_name}, "
                f"nsamples={args.nsamples}, W{args.llm_w_bits}A{args.llm_a_bits}"
            )
            gptq.qwen3vl_rtn_gptq_fwrd_plus(
                wrapper, dataset, mquant_utils.DEV, args.dataset_name, args
            )
            if args.dump_gptq:
                _ensure_parent_dir(args.dump_gptq)
                torch.save(wrapper.model, args.dump_gptq)
                eval_logger.info(f"Dumped MQuant GPTQ model to {args.dump_gptq}")

        _configure_activation_quantizers(wrapper, args)

    if args.llm_static or args.visual_static:
        dataset = _build_calibration_dataset(args)
        wrapper.set_dump_image(getattr(dataset, "dump_image", None))
        eval_logger.info(
            f"Running MQuant static activation calibration: "
            f"dataset={args.dataset_name}, calib_num={args.calib_num}"
        )
        quant_utils.calib_qwen2vl_plus(wrapper, args, dataset, args.calib_num)

    wrapper.model.eval()
    if args.dump_mquant_static:
        if not (args.llm_static or args.visual_static):
            eval_logger.warning(
                "--dump_mquant_static was set without --llm_static/--visual_static; "
                "dumping the final MQuant model anyway."
            )
        _ensure_parent_dir(args.dump_mquant_static)
        torch.save(wrapper.model, args.dump_mquant_static)
        eval_logger.info(f"Dumped static-calibrated MQuant model to {args.dump_mquant_static}")


def _finalize_mquant_args(args):
    if getattr(args, "w_bit", None) is not None:
        args.llm_w_bits = args.w_bit
    if getattr(args, "a_bit", None) is not None:
        args.llm_a_bits = args.a_bit

def parse_eval_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="", help="Path to a yaml file specifying all eval arguments")
    parser.add_argument("--model", default="hf")
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--model_args", default="")
    parser.add_argument("--num_fewshot", type=int, default=None)
    parser.add_argument("--batch_size", "-b", type=str, default=1, metavar="auto|auto:N|N")
    parser.add_argument("--max_batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output_path", default=None, type=str, metavar="= [dir/file.jsonl] [DIR]")
    parser.add_argument("--limit", type=float, default=None)
    parser.add_argument("--use_cache", "-c", type=str, default=None, metavar="DIR")
    parser.add_argument("--cache_requests", type=str, default=None, choices=["true", "refresh", "delete"])
    parser.add_argument("--check_integrity", action="store_true")
    parser.add_argument("--write_out", "-w", action="store_true", default=False)
    parser.add_argument("--log_samples", action="store_true", default=False)
    parser.add_argument("--wandb_log_samples", action="store_true", default=False)
    parser.add_argument("--log_samples_suffix", type=str, default="model_outputs")
    parser.add_argument("--system_instruction", type=str, default=None)
    parser.add_argument("--apply_chat_template", action="store_true", default=False)
    parser.add_argument("--fewshot_as_multiturn", action="store_true", default=False)
    parser.add_argument("--show_config", action="store_true", default=False)
    parser.add_argument("--include_path", type=str, default=None)
    parser.add_argument("--gen_kwargs", default="")
    parser.add_argument("--verbosity", type=str, default="INFO")
    parser.add_argument("--wandb_args", default="")
    parser.add_argument("--timezone", default="Asia/Singapore")
    parser.add_argument("--hf_hub_log_args", type=str, default="")
    parser.add_argument("--predict_only", "-x", action="store_true", default=False)
    default_seed_string = "0,1234,1234,1234"
    parser.add_argument(
        "--seed",
        type=partial(_int_or_none_list_arg_type, 3, 4, default_seed_string),
        default=default_seed_string,
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--process_with_media", action="store_true")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default=None,
        choices=[None, "flash_attention_2", "sdpa", "eager"],
        help="Attention implementation to use (flash_attention_2, sdpa, eager). Appended to model_args automatically.",
    )

    # MQuant quantization parameters. Defaults follow exam/quant_qwen3vl.py.
    parser.add_argument("--method", default=None, choices=["mquant", None])
    parser.add_argument("--quant", action="store_true")
    parser.add_argument("--quant_llm", action="store_true")
    parser.add_argument("--quant_visual_clip", action="store_true")
    parser.add_argument("--quant_cross_attention", action="store_true")
    parser.add_argument("--rotate", action="store_true", default=False)
    parser.add_argument("--rotate_llm", action="store_true", default=False)
    parser.add_argument("--rotate_visual_clip", action="store_true", default=False)
    parser.add_argument("--rotate_visual_cross_attn", action="store_true", default=False)
    parser.add_argument("--rotate_mode", type=str, default="hadamard", choices=["hadamard", "random"])
    parser.add_argument("--w_bit", default=None, type=int, help="Alias for --llm_w_bits.")
    parser.add_argument("--a_bit", default=None, type=int, help="Alias for --llm_a_bits.")
    parser.add_argument("--visual_a_bits", type=int, default=8)
    parser.add_argument("--llm_a_bits", type=int, default=8)
    parser.add_argument("--a_groupsize", type=int, default=-1)
    parser.add_argument("--a_asym", action="store_true", default=False)
    parser.add_argument("--a_clip_ratio", type=float, default=1.0)
    parser.add_argument("--visual_w_bits", type=int, default=4)
    parser.add_argument("--llm_w_bits", type=int, default=4)
    parser.add_argument("--w_groupsize", type=int, default=-1)
    parser.add_argument("--w_asym", action="store_true", default=False)
    parser.add_argument("--visual_w_rtn", action="store_true", default=False)
    parser.add_argument("--llm_w_rtn", action="store_true", default=False)
    parser.add_argument("--visual_w_clip", action="store_true", default=False)
    parser.add_argument("--llm_w_clip", action="store_true", default=False)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--act_order", action="store_true", default=False)
    parser.add_argument("--int8_down_proj", action="store_true", default=False)
    parser.add_argument("--act_per_tensor", action="store_true", default=False)
    parser.add_argument("--nsamples", type=int, default=8)
    parser.add_argument("--skip_names", nargs="+", default=[])
    parser.add_argument("--no_fuse_visual_clip", action="store_true", default=False)
    parser.add_argument("--no_fuse_visual_cross_attn", action="store_true", default=False)
    parser.add_argument("--no_fuse_llm", action="store_true", default=False)
    parser.add_argument("--not_fuse_layer_norms", action="store_true", default=False)
    parser.add_argument("--llm_static", action="store_true", default=False)
    parser.add_argument("--visual_static", action="store_true", default=False)
    parser.add_argument("--calib_num", type=int, default=32)
    parser.add_argument("--calib_mode", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--calibration_json", type=str)
    parser.add_argument("--calibration_image_root", type=str)
    parser.add_argument("--dataset_name", type=str, default="TextVQA_VAL")
    parser.add_argument("--online_visual_hadamard", action="store_true", default=False)
    parser.add_argument("--online_llm_hadamard", action="store_true", default=False)
    parser.add_argument("--fp32_had", action="store_true", default=False)
    parser.add_argument("--dump_gptq", type=str, default=None)
    parser.add_argument("--load_gptq", type=str, default=None)
    parser.add_argument("--dump_mquant_static", type=str, default=None)
    parser.add_argument("--load_mquant_static", type=str, default=None)
    parser.add_argument("--mquant_calibrate_only", action="store_true", default=False)
    parser.add_argument("--visual_split", action="store_true", default=False)
    parser.add_argument("--llm_split", action="store_true", default=False)
    parser.add_argument("--mquant_seed", type=int, default=42)
    parser.add_argument("--mquant_max_new_tokens", type=int, default=2048)

    args = parser.parse_args()
    _finalize_mquant_args(args)
    return args


# ── 核心评估流程 ────────────────────────────────────────────────────────────────

def cli_evaluate(args=None):
    if not args:
        args = parse_eval_args()

    if len(sys.argv) == 1:
        print("┌───────────────────────────────────────────────────────────────────────────────┐")
        print("│ Please provide arguments to evaluate the model. e.g.                          │")
        print("│ `python eval.py --model llava --model_args ... --tasks okvqa`                 │")
        print("│ Use `python eval.py --help` for more information.                             │")
        print("└───────────────────────────────────────────────────────────────────────────────┘")
        sys.exit(1)

    if args.wandb_args:
        if "name" not in args.wandb_args:
            name = f"{args.model}_{args.model_args}_{utils.get_datetime_str(timezone=args.timezone)}"
            name = utils.sanitize_long_string(name)
            args.wandb_args += f",name={name}"
        wandb_logger = WandbLogger(**simple_parse_args_string(args.wandb_args))

    eval_logger.remove()
    eval_logger.add(sys.stdout, colorize=True, level=args.verbosity)
    eval_logger.info(f"Verbosity set to {args.verbosity}")
    os.environ["VERBOSITY"] = args.verbosity
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args_list = []
    results_list = []
    if args.config:
        if not os.path.exists(args.config):
            raise ValueError(f"Config file does not exist: {args.config}")
        with open(args.config, "r") as file:
            config_args = yaml.safe_load(file)
        config_args = [config_args] if type(config_args) != list else config_args
        for config in config_args:
            args_copy = argparse.Namespace(**vars(args))
            for key, value in config.items():
                setattr(args_copy, key, value)
            args_list.append(args_copy)
    else:
        args_list.append(args)

    kwargs_handler = InitProcessGroupKwargs(timeout=datetime.timedelta(seconds=60000))
    accelerator = Accelerator(kwargs_handlers=[kwargs_handler])
    is_main_process = accelerator.is_main_process

    for args in args_list:
        try:
            results, samples = cli_evaluate_single(args)
            results_list.append(results)

            accelerator.wait_for_everyone()
            if is_main_process and args.wandb_args:
                try:
                    wandb_logger.post_init(results)
                    wandb_logger.log_eval_result()
                    if args.wandb_log_samples and samples is not None:
                        wandb_logger.log_eval_samples(samples)
                except Exception as e:
                    eval_logger.info(f"Logging to Weights and Biases failed due to {e}")
        except Exception as e:
            if args.verbosity == "DEBUG":
                raise e
            else:
                traceback.print_exc()
                eval_logger.error(f"Error during evaluation: {e}. Please set `--verbosity=DEBUG` to get more information.")
                results_list.append(None)

    for args, results in zip(args_list, results_list):
        if results is not None:
            print(f"{args.model} ({args.model_args}), gen_kwargs: ({args.gen_kwargs}), limit: {args.limit}, num_fewshot: {args.num_fewshot}, batch_size: {args.batch_size}")
            print(make_table(results))
            if "groups" in results:
                print(make_table(results, "groups"))

    if args.wandb_args:
        wandb_logger.run.finish()


def cli_evaluate_single(args=None):
    _finalize_mquant_args(args)

    if args.include_path is not None:
        eval_logger.info(f"Including path: {args.include_path}")
    task_manager = TaskManager(args.verbosity, include_path=args.include_path, model_name=args.model)

    if args.output_path:
        args.hf_hub_log_args += f",output_path={args.output_path}"
    if os.environ.get("HF_TOKEN", None):
        args.hf_hub_log_args += f",token={os.environ.get('HF_TOKEN')}"

    evaluation_tracker_args = simple_parse_args_string(args.hf_hub_log_args)
    evaluation_tracker = EvaluationTracker(**evaluation_tracker_args)

    if args.predict_only:
        args.log_samples = True
    if (args.log_samples or args.predict_only) and not args.output_path:
        raise ValueError("Specify --output_path if providing --log_samples or --predict_only")
    if args.fewshot_as_multiturn and args.apply_chat_template is False:
        raise ValueError("If fewshot_as_multiturn is set, apply_chat_template must be set to True.")
    if (args.num_fewshot is None or args.num_fewshot == 0) and args.fewshot_as_multiturn:
        raise ValueError("If fewshot_as_multiturn is set, num_fewshot must be greater than 0.")
    if "push_samples_to_hub" in evaluation_tracker_args and not args.log_samples:
        eval_logger.warning("Pushing samples to the Hub requires --log_samples to be set.")
    if args.limit:
        eval_logger.warning("--limit SHOULD ONLY BE USED FOR TESTING.")

    if os.environ.get("LMMS_EVAL_PLUGINS", None):
        args.include_path = [args.include_path] if args.include_path else []
        for plugin in os.environ["LMMS_EVAL_PLUGINS"].split(","):
            package_tasks_location = importlib.util.find_spec(f"{plugin}.tasks").submodule_search_locations[0]
            args.include_path.append(package_tasks_location)

    if getattr(args, "mquant_calibrate_only", False):
        task_names = []
        eval_logger.info("MQuant calibration-only mode: skipping lmms-eval task matching.")
    elif args.tasks is None:
        eval_logger.error("Need to specify task to evaluate.")
        sys.exit()
    elif args.tasks == "list":
        eval_logger.info("Available Tasks:\n - {}".format("\n - ".join(sorted(task_manager.list_all_tasks()))))
        sys.exit()
    elif args.tasks == "list_groups":
        eval_logger.info(task_manager.list_all_tasks(list_subtasks=False, list_tags=False))
        sys.exit()
    elif args.tasks == "list_tags":
        eval_logger.info(task_manager.list_all_tasks(list_groups=False, list_subtasks=False))
        sys.exit()
    elif args.tasks == "list_subtasks":
        eval_logger.info(task_manager.list_all_tasks(list_groups=False, list_tags=False))
        sys.exit()
    else:
        if os.path.isdir(args.tasks):
            import glob
            task_names = []
            for yaml_file in glob.glob(os.path.join(args.tasks, "*.yaml")):
                task_names.append(utils.load_yaml_config(yaml_file))
        else:
            task_list = args.tasks.split(",")
            task_names = task_manager.match_tasks(task_list)
            for task in [t for t in task_list if t not in task_names]:
                if os.path.isfile(task):
                    task_names.append(utils.load_yaml_config(task))
            task_missing = [t for t in task_list if t not in task_names and "*" not in t]
            if task_missing:
                missing = ", ".join(task_missing)
                eval_logger.error(f"Tasks were not found: {missing}")
                raise ValueError(f"Tasks not found: {missing}.")

    eval_logger.info(f"Selected Tasks: {task_names}")
    request_caching_args = request_caching_arg_to_dict(cache_requests=args.cache_requests)
    datetime_str = utils.get_datetime_str(timezone=args.timezone)

    if args.model_args is None:
        args.model_args = ""

    if getattr(args, "attn_implementation", None):
        if args.model_args:
            args.model_args += f",attn_implementation={args.attn_implementation}"
        else:
            args.model_args = f"attn_implementation={args.attn_implementation}"
        eval_logger.info(f"Attention implementation set to: {args.attn_implementation}")

    lm = get_model(args.model).create_from_arg_string(
        args.model_args,
        {"batch_size": args.batch_size, "device": args.device},
    )
    apply_mquant(lm, args)
    if getattr(args, "mquant_calibrate_only", False):
        eval_logger.info("MQuant calibration-only mode requested; skipping lmms-eval evaluation.")
        return None, None
    
    model     = lm._model
    tokenizer = lm._tokenizer
    processor = getattr(lm, "processor", None)

    results = evaluator.simple_evaluate(
        model=lm,
        model_args=args.model_args,
        tasks=task_names,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        device=args.device,
        use_cache=args.use_cache,
        limit=args.limit,
        check_integrity=args.check_integrity,
        write_out=args.write_out,
        log_samples=args.log_samples,
        evaluation_tracker=evaluation_tracker,
        system_instruction=args.system_instruction,
        apply_chat_template=args.apply_chat_template,
        fewshot_as_multiturn=args.fewshot_as_multiturn,
        gen_kwargs=args.gen_kwargs,
        task_manager=task_manager,
        verbosity=args.verbosity,
        predict_only=args.predict_only,
        random_seed=args.seed[0],
        numpy_random_seed=args.seed[1],
        torch_random_seed=args.seed[2],
        fewshot_random_seed=args.seed[3],
        cli_args=args,
        datetime_str=datetime_str,
        **request_caching_args,
    )

    if results is not None:
        if args.log_samples:
            samples = results.pop("samples")
        else:
            samples = None
        dumped = json.dumps(results, indent=4, default=_handle_non_serializable)
        if args.show_config:
            print(dumped)

        evaluation_tracker.save_results_aggregated(
            results=results,
            samples=samples if args.log_samples else None,
            datetime_str=datetime_str,
        )
        if args.log_samples:
            for task_name, config in results["configs"].items():
                evaluation_tracker.save_results_samples(task_name=task_name, samples=samples[task_name])
        if evaluation_tracker.push_results_to_hub or evaluation_tracker.push_samples_to_hub:
            evaluation_tracker.recreate_metadata_card()

        return results, samples
    return None, None


if __name__ == "__main__":
    cli_evaluate()
