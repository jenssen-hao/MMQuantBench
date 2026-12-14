"""
eval_general.py - 通用多模态评估脚本（支持 MBQ 伪量化）

修复了原 main.py 的 bug：量化后的 lm 没有被传入 evaluator，
evaluator 内部会重新创建未量化的新模型。现在直接传入预加载（并已量化）的 lm。

使用示例
--------
# 无量化基线
python eval_general.py --model qwen3_vl --model_args pretrained=/path/to/model --tasks textvqa

# MBQ W4A8 伪量化（scales 已由 main_quant.py 预计算）
python eval_general.py --model qwen3_vl --model_args pretrained=/path/to/model \
    --tasks textvqa,gqa --method mbq --pseudo_quant \
    --w_bit 4 --a_bit 8 --scale_path scale_cache/mbq/qwen3vl_w4a8.pt
"""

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

from qmllm.models import get_process_model
from qmllm.methods.mbq.entry import mbq_entry


# ── 与 main.py 相同的工具函数 ──────────────────────────────────────────────────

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


# ── 参数解析（与 main.py 一致，method 新增 mquant 选项槽位）─────────────────────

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

    # MBQ quantization parameters
    parser.add_argument("--method", default=None, choices=["mbq", None])
    parser.add_argument("--w_bit", default=8, type=int)
    parser.add_argument("--a_bit", default=16, type=int)
    parser.add_argument("--w_group", default=128, type=int)
    parser.add_argument("--scale_path", default=None, type=str)
    parser.add_argument("--pseudo_quant", action="store_true")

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

    # ── 第一步：加载模型 ────────────────────────────────────────────────────────
    # lm 是 lmms-eval 的模型实例，用于后续评估。
    # model / tokenizer / processor 是从 lm 中提取的裸 transformers 对象，
    # 供量化算法直接使用。对 model 的原地修改会同步反映到 lm._model，
    # 因此评估时直接传 model=lm 即可使用量化后的模型。
    lm = get_model(args.model).create_from_arg_string(
        args.model_args,
        {"batch_size": args.batch_size, "device": args.device},
    )
    model     = lm._model
    tokenizer = lm._tokenizer
    processor = getattr(lm, "processor", None)

    # ── 第二步：应用 MBQ 伪量化（如果指定了 --method mbq --pseudo_quant）────────
    if args.method == "mbq" and args.pseudo_quant:
        Process_ModelClass = get_process_model(args.model)
        process_model = Process_ModelClass(model, tokenizer, processor)

        wa_quant = args.w_bit < 16 and args.a_bit < 16
        mbq_entry(
            process_model,
            prompt_inputs=None,
            prompt_kwargs=None,
            run_mbq_process=False,
            pseudo_quant=True,
            scale_path=args.scale_path,
            q_group_size=args.w_group,
            w_bit=args.w_bit,
            a_bit=args.a_bit,
            wa_quant=wa_quant,
        )

    # ── 第三步：用（已量化的）lm 直接评估 ─────────────────────────────────────────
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
