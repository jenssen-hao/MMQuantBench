import torch
import torch.nn as nn
import argparse
import datetime
import os
import functools
from loguru import logger
from evaluation.eval import eval_dataset
from fake_quant import quant_utils
from fake_quant import utils
from fake_quant import hadamard_utils
from fake_quant.internvl3_rotation import (
    fuse_internvl3_layer_norms,
    rotate_internvl3_model,
)
from fake_quant.gptq.internvl3_gptq_plus import internvl3_rtn_gptq_fwrd_plus

from vlmeval.config import supported_VLM
from vlmeval.vlm.internvl_chat import InternVLChat

torch.set_grad_enabled(False)

Model_Setting = {
    "InternVL3-1B": "weights/InternVL3-1B",
    "InternVL3-2B": "weights/InternVL3-2B",
    "InternVL3-8B": "weights/InternVL3-8B",
    "InternVL3-14B": "weights/InternVL3-14B",
    "InternVL3-38B": "weights/InternVL3-38B",
    "InternVL3-78B": "weights/InternVL3-78B",
    "InternVL3_5-1B": "weights/InternVL3_5-1B",
    "InternVL3_5-2B": "weights/InternVL3_5-2B",
    "InternVL3_5-8B": "weights/InternVL3_5-8B",
    "InternVL3_5-78B": "weights/InternVL3_5-78B",
}

for _name, _path in Model_Setting.items():
    if _name not in supported_VLM:
        supported_VLM[_name] = functools.partial(
            InternVLChat, model_path=_path, version="V2.0"
        )


def init_logger(args):
    logger_file = str(datetime.datetime.now().strftime("%m-%d %H:%M:%S")) + ".log"
    os.makedirs("log", exist_ok=True)
    if args.model_name is not None:
        logger_file = args.model_name + "_" + logger_file
    logger_file = "log/" + logger_file
    logger.add(logger_file)


def main(args):
    model_name = args.model_name
    model_path = Model_Setting.get(model_name, args.model_path)
    if model_path is None:
        raise ValueError(
            f"Model {model_name} not found in Model_Setting and --model_path not provided."
        )

    if model_name not in supported_VLM:
        supported_VLM[model_name] = functools.partial(
            InternVLChat, model_path=model_path, version="V2.0"
        )

    model = supported_VLM[model_name](model_path=model_path)

    llm_config = model.model.config.llm_config
    tie_word_embeddings = getattr(llm_config, "tie_word_embeddings", False)
    if tie_word_embeddings:
        new_output_weight = (
            model.model.language_model.model.embed_tokens.weight.clone().detach()
        )
        model.model.language_model.lm_head = nn.Linear(
            in_features=new_output_weight.shape[1],
            out_features=new_output_weight.shape[0],
            bias=False,
        ).to(
            model.model.language_model.lm_head.weight.device
        ).to(
            model.model.language_model.lm_head.weight.dtype
        )
        with torch.no_grad():
            model.model.language_model.lm_head.weight.copy_(new_output_weight)

    quant_utils.fuse_internvl(model)

    utils.seed_everything(args.seed)
    if not args.not_fuse_layer_norms:
        fuse_internvl3_layer_norms(model, args)
    if args.rotate:
        rotate_internvl3_model(model.model, args)

    if not args.quant and args.online_llm_hadamard:
        if args.rotate_llm:
            args.quant_llm = True
        quant_utils.internvl_add_act_qaunt(model, args)
        qlayers = quant_utils.find_qlayers(
            model.model.language_model, layers=[quant_utils.ActQuantWrapper]
        )
        for name in qlayers:
            if "mlp.down_proj" in name:
                had_K, K = hadamard_utils.get_hadK(llm_config.intermediate_size)
                qlayers[name].online_full_had = True
                qlayers[name].had_K = had_K
                qlayers[name].K = K
                qlayers[name].fp32_had = args.fp32_had
                if getattr(llm_config, "need_pad", False):
                    hook = functools.partial(
                        utils.revise_down_input,
                        new_size=llm_config.intermediate_size,
                    )
                    qlayers[name].register_forward_pre_hook(hook)

    if not args.quant and args.online_visual_hadamard:
        if args.rotate_visual_clip:
            args.quant_visual_clip = True
        quant_utils.internvl_add_act_qaunt(model, args)
        qlayers = quant_utils.find_qlayers(
            model.model.vision_model, layers=[quant_utils.ActQuantWrapper]
        )
        for name in qlayers:
            if "mlp.fc2" in name:
                had_K, K = hadamard_utils.get_hadK(
                    int(model.model.config.vision_config.intermediate_size)
                )
                qlayers[name].online_full_had = True
                qlayers[name].had_K = had_K
                qlayers[name].K = K
                qlayers[name].fp32_had = args.fp32_had

    if args.quant:
        if args.online_llm_hadamard:
            if args.rotate_llm:
                args.quant_llm = True
        if args.online_visual_hadamard:
            if args.rotate_visual_clip:
                args.quant_visual_clip = True
        quant_utils.internvl_add_act_qaunt(model, args)

        if args.online_llm_hadamard and args.rotate_llm:
            print("adding online hadamard rotation")
            qlayers = quant_utils.find_qlayers(
                model.model.language_model, layers=[quant_utils.ActQuantWrapper]
            )
            for name in qlayers:
                if "mlp.down_proj" in name:
                    had_K, K = hadamard_utils.get_hadK(llm_config.intermediate_size)
                    qlayers[name].online_full_had = True
                    qlayers[name].had_K = had_K
                    qlayers[name].K = K
                    qlayers[name].fp32_had = args.fp32_had
                    qlayers[name].split = args.llm_split
                    if args.llm_split:
                        qlayers[name].split_weights()
                    if getattr(llm_config, "need_pad", False):
                        hook = functools.partial(
                            utils.revise_down_input,
                            new_size=llm_config.intermediate_size,
                        )
                        qlayers[name].register_forward_pre_hook(hook)

        if args.online_visual_hadamard and args.rotate_visual_clip:
            print("adding online hadamard rotation")
            qlayers = quant_utils.find_qlayers(
                model.model.vision_model, layers=[quant_utils.ActQuantWrapper]
            )
            for name in qlayers:
                if "mlp.fc2" in name:
                    had_K, K = hadamard_utils.get_hadK(
                        int(model.model.config.vision_config.intermediate_size)
                    )
                    qlayers[name].online_full_had = True
                    qlayers[name].had_K = had_K
                    qlayers[name].K = K
                    qlayers[name].fp32_had = args.fp32_had
                    qlayers[name].split = args.visual_split
                    if args.visual_split:
                        qlayers[name].split_weights()

        model.model.to(utils.DEV)

        if args.load_gptq:
            print("Loading GPTQ model from: ", args.load_gptq)
            model.model = torch.load(args.load_gptq)
        else:
            from vlmeval.dataset import build_dataset

            dataset = build_dataset(args.dataset_name)
            if not hasattr(model, "dump_image_func"):
                model.set_dump_image(dataset.dump_image)

            internvl3_rtn_gptq_fwrd_plus(
                model, dataset, utils.DEV, args.dataset_name, args
            )
            if args.dump_gptq:
                torch.save(model.model, args.dump_gptq)
                print("Dumped the GPTQ model to: ", args.dump_gptq)

        if args.visual_a_bits < 16 or args.visual_static:
            if args.visual_static and args.visual_a_bits >= 16:
                print("if you want to run act with fp16, please set --static False")
            qlayers = quant_utils.find_qlayers(
                model.model.vision_model, layers=[quant_utils.ActQuantWrapper]
            )
            qlayers.update(
                quant_utils.find_qlayers(
                    model.model.mlp1, layers=[quant_utils.ActQuantWrapper]
                )
            )
            for name in qlayers:
                if any(p_name in name for p_name in args.skip_names):
                    continue
                qlayers[name].quantizer.configure(
                    bits=args.visual_a_bits,
                    groupsize=args.a_groupsize,
                    sym=not (args.a_asym),
                    clip_ratio=args.a_clip_ratio,
                    act_per_tensor=args.act_per_tensor,
                    static=args.visual_static,
                    observer_type="minmax",
                )

        if args.llm_a_bits < 16 or args.llm_static:
            if args.llm_static and args.llm_a_bits >= 16:
                print("if you want to run act with fp16, please set --static False")
            qlayers = quant_utils.find_qlayers(
                model.model.language_model, layers=[quant_utils.ActQuantWrapper]
            )
            for name in qlayers:
                if any(p_name in name for p_name in args.skip_names):
                    continue
                qlayers[name].quantizer.configure(
                    bits=args.llm_a_bits,
                    groupsize=args.a_groupsize,
                    sym=not (args.a_asym),
                    clip_ratio=args.a_clip_ratio,
                    act_per_tensor=args.act_per_tensor,
                    static=args.llm_static,
                    observer_type="minmax",
                )

    from vlmeval.dataset import build_dataset

    dataset = build_dataset(args.dataset_name)

    if not hasattr(model, "dump_image_func"):
        model.set_dump_image(dataset.dump_image)

    if args.llm_static or args.visual_static:
        quant_utils.calib_vqa_plus(model, args, dataset, args.calib_num)

    eval_dataset(
        model,
        dataset,
        args.dataset_name,
        model_name=model_name,
        verbose=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="InternVL3-8B")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--quant", action="store_true")

    parser.add_argument(
        "--rotate", action="store_true", default=False, help="Rotate the model."
    )
    parser.add_argument("--analysis", action="store_true", default=False)
    parser.add_argument("--analysis_c_proj", action="store_true", default=False)
    parser.add_argument(
        "--draw_save_path", type=str, default="output/internvl3_base"
    )
    parser.add_argument(
        "--rotate_visual_clip", action="store_true", default=False,
        help="Rotate the visual encoder.",
    )
    parser.add_argument(
        "--rotate_visual_cross_attn", action="store_true", default=False,
        help="Rotate the visual cross attention.",
    )
    parser.add_argument(
        "--rotate_llm", action="store_true", default=False,
        help="Rotate the LLM.",
    )
    parser.add_argument(
        "--rotate_mode", type=str, default="hadamard", choices=["hadamard", "random"]
    )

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
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--int8_down_proj", action="store_true", default=False)
    parser.add_argument("--quant_llm", action="store_true", default=False)
    parser.add_argument("--quant_visual_clip", action="store_true", default=False)
    parser.add_argument("--quant_cross_attention", action="store_true", default=False)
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
    parser.add_argument("--eval_num", type=int, default=32)
    parser.add_argument("--calib_mode", type=str, default="v2")
    parser.add_argument("--analysis_num", type=int, default=32)
    parser.add_argument("--analysis_mode", type=str, default="v1")
    parser.add_argument("--dataset_name", type=str, default="TextVQA_VAL")
    parser.add_argument("--analysis_text", action="store_true", default=False)

    parser.add_argument("--online_visual_hadamard", action="store_true", default=False)
    parser.add_argument("--online_llm_hadamard", action="store_true", default=False)
    parser.add_argument("--fp32_had", action="store_true", default=False)

    parser.add_argument("--dump_gptq", type=str, default=None)
    parser.add_argument("--load_gptq", type=str, default=None)
    parser.add_argument("--visual_split", action="store_true", default=False)
    parser.add_argument("--llm_split", action="store_true", default=False)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--name", type=str, default=None)

    args = parser.parse_args()
    if args.name is None:
        args.name = args.model_name
    init_logger(args)
    main(args)
