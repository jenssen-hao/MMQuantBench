import argparse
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


def _parse_pretrained_from_model_args(model_args: str) -> str:
    parsed = simple_parse_args_string(model_args or "")
    pretrained = parsed.get("pretrained", "")
    if pretrained is None:
        return ""
    return str(pretrained).strip("\"'")


def _first_real_device(module: torch.nn.Module) -> torch.device:
    for tensor in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True)):
        if tensor is not None and tensor.device.type != "meta":
            return tensor.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _normalise_device(device):
    if device is None:
        return None
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    if isinstance(device, str):
        if device == "disk":
            return torch.device("cpu")
        return torch.device(device)
    return torch.device(device)


def _device_from_map(device_map, module_names):
    if not device_map:
        return None
    best_match = None
    best_len = -1
    for module_name in module_names:
        for key, device in device_map.items():
            if (
                module_name == key
                or module_name.startswith(f"{key}.")
                or key.startswith(f"{module_name}.")
                or key == ""
            ):
                if len(key) > best_len:
                    best_match = device
                    best_len = len(key)
    return _normalise_device(best_match)


def _get_hf_model(lm):
    if hasattr(lm, "model"):
        return lm.model
    return lm._model


def _patch_internvl_auto_tokenizer():
    from transformers import AutoTokenizer, Qwen2Tokenizer

    if getattr(AutoTokenizer, "_masquant_internvl_patched", False):
        return

    original_from_pretrained = AutoTokenizer.from_pretrained

    def patched_from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs):
        path_text = str(pretrained_model_name_or_path).lower()
        if "internvl" not in path_text:
            return original_from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs)
        fallback_kwargs = dict(kwargs)
        fallback_kwargs.pop("use_fast", None)
        fallback_kwargs.pop("legacy", None)
        fallback_kwargs.setdefault("fix_mistral_regex", True)
        try:
            return Qwen2Tokenizer.from_pretrained(pretrained_model_name_or_path, *inputs, **fallback_kwargs)
        except Exception:
            return original_from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs)

    AutoTokenizer.from_pretrained = patched_from_pretrained
    AutoTokenizer._masquant_internvl_patched = True


def _build_masquant_args(args, model_path: str) -> argparse.Namespace:
    mas_args = argparse.Namespace()
    mas_args.model = model_path
    mas_args.net = args.net or os.path.basename(model_path.rstrip("/"))
    mas_args.mode = "train"
    mas_args.wbits = args.wbits
    mas_args.abits = args.abits
    mas_args.group_size = args.group_size
    mas_args.symmetric = args.symmetric
    mas_args.disable_zero_point = args.disable_zero_point
    mas_args.a_dynamic_method = args.a_dynamic_method
    mas_args.w_dynamic_method = args.w_dynamic_method
    mas_args.lwc = False
    mas_args.let = True
    mas_args.batch_size = int(args.batch_size) if str(args.batch_size).isdigit() else 1
    mas_args.weight_quant_params = {
        "n_bits": mas_args.wbits,
        "per_channel_axes": [0],
        "symmetric": mas_args.symmetric,
        "dynamic_method": mas_args.w_dynamic_method,
        "group_size": mas_args.group_size,
        "lwc": mas_args.lwc,
        "disable_zero_point": mas_args.disable_zero_point,
    }
    mas_args.act_quant_params = {
        "n_bits": mas_args.abits,
        "per_channel_axes": [],
        "symmetric": True,
        "dynamic_method": mas_args.a_dynamic_method,
    }
    mas_args.q_quant_params = {
        "n_bits": mas_args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": mas_args.a_dynamic_method,
    }
    mas_args.k_quant_params = dict(mas_args.q_quant_params)
    mas_args.v_quant_params = dict(mas_args.q_quant_params)
    mas_args.p_quant_params = {"n_bits": 16, "metric": "fix0to1"}
    return mas_args


def apply_masquant(lm, args):
    if args.method != "masquant":
        return
    if not args.resume:
        raise ValueError("MASQuant evaluation requires --resume/--mas_params pointing to mas_parameters.pth")
    if not os.path.exists(args.resume):
        raise FileNotFoundError(f"MASQuant parameter file does not exist: {args.resume}")

    os.environ["inference_mode"] = args.inference_mode

    model_path = args.masquant_model_path or _parse_pretrained_from_model_args(args.model_args)
    if not model_path:
        raise ValueError("Cannot infer model path. Set pretrained=... in --model_args or pass --masquant_model_path.")

    hf_model = _get_hf_model(lm)
    model_path_lower = model_path.lower()
    is_qwen3_vl = "qwen3-vl" in model_path_lower
    is_internvl = "internvl" in model_path_lower
    if not (is_qwen3_vl or is_internvl):
        raise NotImplementedError("This MASQuant eval entry currently supports Qwen3-VL and InternVL.")

    from quantize.masquant import (
        get_qwen_vl_core,
        install_qwen3_multimodal_mask_hook,
        install_internvl_multimodal_mask_hook,
        get_internvl_layers,
        get_internvl_llm_config,
        move_layer_for_masquant,
        has_meta_tensor,
    )
    from quantize.utils import reuse_scale
    from models.int_qwen3_vl_layer import QuantQwen3VLDecoderLayer
    from models.int_internvl_qwen3_layer import QuantInternVLQwen3DecoderLayer

    mas_args = _build_masquant_args(args, model_path)
    if is_internvl:
        core = hf_model
        layers = get_internvl_layers(hf_model)
        qconfig = get_internvl_llm_config(hf_model)
        QuantLayer = QuantInternVLQwen3DecoderLayer
        layer_device_names = [
            "model.language_model.model.layers.{layer_idx}",
            "language_model.model.layers.{layer_idx}",
        ]
    else:
        core = get_qwen_vl_core(hf_model)
        layers = core.language_model.layers
        qconfig = hf_model.config.text_config
        QuantLayer = QuantQwen3VLDecoderLayer
        layer_device_names = [
            "model.language_model.layers.{layer_idx}",
            "language_model.layers.{layer_idx}",
        ]
    mas_parameters = torch.load(args.resume, map_location="cpu", weights_only=False)
    device_map = getattr(hf_model, "hf_device_map", None)

    eval_logger.info(f"Applying MASQuant from {args.resume}")
    eval_logger.info(f"MASQuant inference_mode={args.inference_mode}, W{args.wbits}A{args.abits}")

    old_use_cache = getattr(qconfig, "use_cache", None)
    if old_use_cache is not None:
        qconfig.use_cache = False

    for layer_idx, layer in enumerate(layers):
        layer_state = mas_parameters.get(layer_idx, mas_parameters.get(str(layer_idx), None))
        if layer_state is None:
            raise KeyError(f"Missing MASQuant parameters for layer {layer_idx}")

        target_device = _device_from_map(
            device_map,
            [name.format(layer_idx=layer_idx) for name in layer_device_names],
        )
        if target_device is None:
            target_device = _first_real_device(layer)
        if args.masquant_device:
            target_device = torch.device(args.masquant_device)
        if has_meta_tensor(layer):
            layer = move_layer_for_masquant(layer, target_device)

        qlayer = QuantLayer(
            qconfig,
            layer,
            mas_args,
            layer_idx=layer_idx,
        )
        missing, unexpected = qlayer.load_state_dict(layer_state, strict=False)
        if unexpected:
            eval_logger.warning(f"Layer {layer_idx} unexpected MASQuant keys: {unexpected[:8]}")
        if missing and args.verbosity == "DEBUG":
            eval_logger.debug(f"Layer {layer_idx} missing non-MASQuant keys: {missing[:8]}")
        if args.inference_mode == "merged_scales":
            reuse_scale(qlayer, mas_args)

        qlayer.set_quant_state(weight_quant=True, act_quant=True)
        qlayer.eval()
        layers[layer_idx] = qlayer.to(target_device)

    if old_use_cache is not None:
        qconfig.use_cache = old_use_cache

    if is_internvl:
        install_internvl_multimodal_mask_hook(core)
    else:
        install_qwen3_multimodal_mask_hook(core)

    if device_map and not args.no_masquant_redispatch:
        try:
            from accelerate import dispatch_model

            dispatch_model(hf_model, device_map=device_map, force_hooks=True)
            eval_logger.info("Re-dispatched MASQuant model with the existing HF device_map.")
        except Exception as exc:
            eval_logger.warning(f"Could not re-dispatch MASQuant model: {exc}")

    hf_model.eval()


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
    parser.add_argument("--method", default=None, choices=["masquant", None])
    parser.add_argument("--resume", "--mas_params", dest="resume", default=None, type=str)
    parser.add_argument("--masquant_model_path", default=None, type=str)
    parser.add_argument("--w_bit", "--wbits", dest="wbits", default=4, type=int)
    parser.add_argument("--a_bit", "--abits", dest="abits", default=8, type=int)
    parser.add_argument("--group_size", default=0, type=int)
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument("--disable_zero_point", action="store_true")
    parser.add_argument("--a_dynamic_method", type=str, default="per_token", choices=["per_token"])
    parser.add_argument("--w_dynamic_method", type=str, default="per_channel", choices=["per_channel"])
    parser.add_argument("--inference_mode", default="split_scales", choices=["split_scales", "merged_scales"])
    parser.add_argument("--net", type=str, default=None)
    parser.add_argument("--masquant_device", type=str, default=None)
    parser.add_argument("--no_masquant_redispatch", action="store_true")

    args = parser.parse_args()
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

    if args.tasks is None:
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

    if "internvl" in args.model.lower() or "internvl" in _parse_pretrained_from_model_args(args.model_args).lower():
        _patch_internvl_auto_tokenizer()

    lm = get_model(args.model).create_from_arg_string(
        args.model_args,
        {"batch_size": args.batch_size, "device": args.device},
    )

    apply_masquant(lm, args)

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
