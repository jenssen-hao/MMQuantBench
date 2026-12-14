import torch
import torch.nn as nn
import tqdm
import copy
import gc
import functools
import os
from collections import defaultdict
from typing import List

import numpy as np
from torch.nn import CrossEntropyLoss
from transformers.models.bloom.modeling_bloom import BloomForCausalLM
from transformers.models.opt.modeling_opt import OPTForCausalLM
from transformers.models.llama.modeling_llama import LlamaForCausalLM

from qmllm.utils.search import append_str_prefix, get_op_name

from qmllm.methods.mbq.quantize.auto_scale_wa_distort import auto_scale_block_wa_distort
from qmllm.methods.mbq.quantize.auto_scale_wa import auto_scale_block_wa
from qmllm.methods.mbq.quantize.auto_scale_distort import auto_scale_block_distort
from qmllm.methods.mbq.quantize.auto_scale import auto_scale_block, apply_scale
from qmllm.quantization.qlinear import WALinear
from qmllm.quantization.quant_funcs import pseudo_quantize_tensor
from .quantizer import get_module_by_name_suffix


__all__ = ["run_mbq"]


def _iter_batch_slices(batch_size, micro_batch):
    for start in range(0, batch_size, micro_batch):
        yield start, min(start + micro_batch, batch_size)


def _is_cuda_oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower()
    )


def _select_reweight_grad_anchor(inputs):
    for key in ("inputs_embeds", "pixel_values"):
        value = inputs.get(key)
        if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
            return key
    return None


def _slice_batch_value(key, value, start, end, batch_size, device):
    if isinstance(value, torch.Tensor):
        if key == "position_ids" and value.dim() >= 3 and value.shape[0] in (3, 4) and value.shape[1] == batch_size:
            value = value[:, start:end]
        elif value.dim() >= 2 and value.shape[0] == batch_size:
            value = value[start:end]
        if value.device != device:
            value = value.to(device)
        return value
    if isinstance(value, tuple):
        return tuple(_slice_batch_value(key, v, start, end, batch_size, device) for v in value)
    if isinstance(value, list):
        return [_slice_batch_value(key, v, start, end, batch_size, device) for v in value]
    if isinstance(value, dict):
        return {k: _slice_batch_value(k, v, start, end, batch_size, device) for k, v in value.items()}
    return value


def _slice_kwargs(kwargs, start, end, batch_size, device):
    return {
        k: _slice_batch_value(k, v, start, end, batch_size, device)
        for k, v in kwargs.items()
    }


def _auto_micro_batch_size(x, device, memory_multiplier=24):
    batch_size = x.shape[0]
    if batch_size <= 1:
        return batch_size, "single-sample", None

    fixed_micro_batch = os.environ.get("MBQ_SCALE_SEARCH_MB")
    if fixed_micro_batch:
        try:
            return max(1, min(batch_size, int(fixed_micro_batch))), "env", None
        except ValueError:
            pass

    if device.type != "cuda" or not torch.cuda.is_available():
        return batch_size, "non-cuda", None

    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        cached_bytes = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        available_bytes = free_bytes + max(cached_bytes, 0)
    except Exception:
        return max(1, min(batch_size, 8)), "fallback", None

    sample_bytes = max(1, x[0].numel() * x.element_size())
    budget_bytes = max(int(available_bytes * 0.35), 256 * 1024 * 1024)
    micro_batch = budget_bytes // max(1, sample_bytes * memory_multiplier)
    micro_batch = max(1, min(batch_size, int(micro_batch)))
    info = {
        "available_gb": available_bytes / (1024 ** 3),
        "sample_mb": sample_bytes / (1024 ** 2),
        "memory_multiplier": memory_multiplier,
    }
    return micro_batch, "auto", info


def _log_micro_batch(context, micro_batch, batch_size, source, info=None):
    if info is None:
        print(f"[MBQ micro-batch] {context}: {micro_batch}/{batch_size} ({source})")
    else:
        print(
            f"[MBQ micro-batch] {context}: {micro_batch}/{batch_size} ({source}, "
            f"available={info['available_gb']:.2f}GiB, sample={info['sample_mb']:.2f}MiB, "
            f"mult={info['memory_multiplier']})"
        )


@torch.no_grad()
def _forward_layer_microbatched(layer, x, layer_kwargs, memory_multiplier=24):
    device = next(layer.parameters()).device
    batch_size = x.shape[0]
    micro_batch, mb_source, mb_info = _auto_micro_batch_size(x, device, memory_multiplier=memory_multiplier)
    _log_micro_batch(
        f"distort-next-input {layer.__class__.__name__}",
        micro_batch,
        batch_size,
        mb_source,
        mb_info,
    )

    while True:
        outputs = []
        try:
            for start, end in _iter_batch_slices(batch_size, micro_batch):
                batch_x = x[start:end].to(device)
                batch_kwargs = _slice_kwargs(layer_kwargs, start, end, batch_size, device)
                out = layer(batch_x, **batch_kwargs)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                outputs.append(out.detach().cpu())
                del batch_x, batch_kwargs, out
            result = torch.cat(outputs, dim=0)
            outputs.clear()
            return result
        except Exception as error:
            outputs.clear()
            if not _is_cuda_oom(error) or micro_batch <= 1:
                raise
            del error
            gc.collect()
            torch.cuda.empty_cache()
            micro_batch = max(1, micro_batch // 2)
            print(f"[MBQ micro-batch] distort-next-input OOM retry: {micro_batch}/{batch_size}")


class GradCacheHook:
    def __init__(self, vis_masks, cap_masks):
        if vis_masks is None or cap_masks is None:
            raise ValueError
        self.hooks = []
        self.vis_masks = vis_masks.cpu()
        self.cap_masks = cap_masks.cpu()
        self.steps = {}
        self.grad_dict = {}


    def cache_grad_hook(self, module, inp, out, name):
        # initialize step counter, we use step counter to find the right mask for the grad
        if name not in self.steps:
            self.steps[name] = 0

        if name not in self.grad_dict:
            self.grad_dict[name] = {"vis_grad": [], "cap_grad": []}

        output_grad = out[0].float()
        step = self.steps[name]

        B, N, C = output_grad.shape

        for batch_idx in range(B):
            vis_mask = self.vis_masks[step]
            cap_mask = self.cap_masks[step]

            vis_grad = output_grad[batch_idx][vis_mask]
            cap_grad = output_grad[batch_idx][cap_mask]

            ## 这里做mean是每一个样本针对token、channel维度做mean
            vis_grad_avg = vis_grad.abs().mean()
            cap_grad_avg = cap_grad.abs().mean()

            self.grad_dict[name]["vis_grad"].append(vis_grad_avg.detach().cpu())
            self.grad_dict[name]["cap_grad"].append(cap_grad_avg.detach().cpu())

            step = step + 1

        self.steps[name] = step


    def register_hooks(self, layers):
        for n, m in layers.named_modules():
            if isinstance(m, nn.Linear) and any([_ in n for _ in ["wo", "w2", "down_proj", "o_proj", "v_proj", "gate_proj", "up_proj", "w1", "w3"]]):
                # print(f"Registering hook for layer.{n}")
                self.hooks.append(
                    m.register_full_backward_hook(
                        functools.partial(self.cache_grad_hook, name=f"layers.{n}")
                    )
                )


    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


    def get_grad_dict(self):
        return self.grad_dict
    

    def get_avg_grad_dict(self):
        avg_grad_dict = {}

        for name, grad_values in self.grad_dict.items():

            ## 这里mean是对calibration数据集中的样本梯度做mean
            mean_vis = torch.mean(torch.stack(grad_values["vis_grad"]))
            mean_cap = torch.mean(torch.stack(grad_values["cap_grad"]))

            avg_grad_dict[name] = {
                "vis_avg_grad": mean_vis.item(),
                "cap_avg_grad": mean_cap.item()
            }

        return avg_grad_dict
    

def get_named_linears(module):
    return {name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)}


def get_blocks(model):
    if model.__class__.__name__ == "LlamaForCausalLM":
        layers = model.model.layers
    elif model.__class__.__name__ == "LlavaLlamaForCausalLM":
        # layers = [model.model.layers, model.model.vision_tower.vision_tower.vision_model.encoder.layers]
        layers = model.model.layers
    elif model.__class__.__name__ == "LlavaQwenForCausalLM":
        layers = model.model.layers
    elif model.__class__.__name__ == "InternLM2ForCausalLM":
        layers = model.model.layers
    elif model.__class__.__name__ == "InternVLChatModel":
        layers = model.language_model.model.layers
    elif model.__class__.__name__ == "Qwen2VLForConditionalGeneration":
        layers = model.model.layers
    elif model.__class__.__name__ == "Qwen3VLForConditionalGeneration":
        layers = model.language_model.layers
    elif model.__class__.__name__ == "LlavaLlamaModel":
        layers = model.llm.model.layers
    elif isinstance(model, OPTForCausalLM):
        layers = model.model.decoder.layers
    elif isinstance(model, BloomForCausalLM):
        layers = model.transformer.h
    elif "mpt" in str(model.__class__).lower():
        layers = model.transformer.blocks
    elif "falcon" in str(model.__class__).lower():
        layers = model.transformer.h
    elif "bigcode" in str(model.__class__).lower():
        layers = model.transformer.h
    elif "neox" in str(model.__class__).lower():
        layers = model.gpt_neox.layers
    else:
        raise NotImplementedError(type(model))
    return layers


def move_embed(model, device):
    if isinstance(model, LlamaForCausalLM):
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)
    elif isinstance(model, OPTForCausalLM):
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(device)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(
            device
        )
    elif isinstance(model, BloomForCausalLM):
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
        model.transformer.word_embeddings_layernorm = (
            model.transformer.word_embeddings_layernorm.to(device)
        )
    elif "mpt" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.emb_drop = model.transformer.emb_drop.to(device)
    elif "falcon" in str(model.__class__).lower():
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
    elif "bigcode" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.wpe = model.transformer.wpe.to(device)
        model.transformer.drop = model.transformer.drop.to(device)
    elif "neox" in str(model.__class__).lower():
        model.gpt_neox.embed_in = model.gpt_neox.embed_in.to(device)
        model.gpt_neox.emb_dropout = model.gpt_neox.emb_dropout.to(device)
        model.embed_out = model.embed_out.to(device)
    elif model.__class__.__name__ == "LlavaLlamaForCausalLM":
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.vision_tower.vision_tower.vision_model.embeddings.to(device)
    elif model.__class__.__name__ == "LlavaQwenForCausalLM":
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        # model.model.rotary_emb = model.model.rotary_emb.to(device)
    elif model.__class__.__name__ == "InternLM2ForCausalLM":
        model.model.tok_embeddings = model.model.tok_embeddings.to(device)
    elif model.__class__.__name__ == "InternVLChatModel":
        if hasattr(model.language_model.model, "embed_tokens"):
            model.language_model.model.embed_tokens = model.language_model.model.embed_tokens.to(device)
        elif hasattr(model.language_model.model, "tok_embeddings"):
            model.language_model.model.tok_embeddings = model.language_model.model.tok_embeddings.to(device)
        else:
            raise AttributeError(f"Unsupported InternVL language embedding module: {type(model.language_model.model)}")
    elif model.__class__.__name__ == "Qwen2VLForConditionalGeneration":
        model.model.embed_tokens = model.model.embed_tokens.to(device)
    elif model.__class__.__name__ == "Qwen3VLForConditionalGeneration":
        model.language_model.embed_tokens = model.language_model.embed_tokens.to(device)
    elif model.__class__.__name__ == "LlavaLlamaModel":
        model.llm.model.embed_tokens = model.llm.model.embed_tokens.to(device)
    else:
        raise NotImplementedError(type(model))


def process_input(prompt_inputs, prompt_kwargs):
    inputs = {**prompt_inputs, **prompt_kwargs}
    inputs["use_cache"] = False
    vision_mask = inputs.pop("vision_mask", None)
    caption_mask = inputs.pop("caption_mask", None)
    
    return inputs, vision_mask, caption_mask


@torch.no_grad()
def run_mbq(
    model,
    prompt_inputs,
    prompt_kwargs,
    w_bit,
    a_bit,
    q_config,
    auto_scale=True,
    loss_mode="mae",
    wa_quant=False,
    reweight=False,
    distort=False
):
    if "bigcode" in str(model.model.__class__).lower():
        # otherwise attention_mask will always be on cpu.
        model.transformer.bias = model.transformer.bias.to("cuda")

    layers = get_blocks(model.model)

    inps = []
    layer_kwargs = {}

    layers[0] = layers[0].cuda()
    move_embed(model.model, "cuda")

    # get input and kwargs to layer 0
    # with_kwargs is only supported in PyTorch 2.0
    # use this Catcher hack for now
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            inps.append(inp)
            layer_kwargs.update(kwargs)
            raise ValueError  # 提前退出 early exit to break later inference

    # patch layer 0 to catch input and kwargs
    layers[0] = Catcher(layers[0])

    inputs, vision_mask, caption_mask = process_input(prompt_inputs, prompt_kwargs)

    model.to_cuda()
    
    # 这个获取输入的forward在第一层就会报valuerror，在获得第一层输入后forward就退出了
    try:
        model(**inputs)
    except ValueError: # work with early exit
        pass

    model.to_cpu()
    layers[0] = layers[0].module  # 恢复原第一层，去掉Catcher
    inps = inps[0]
    layer_kwargs["use_cache"] = False

    layers[0] = layers[0].cpu()
    move_embed(model.model, "cpu")

    gc.collect()
    torch.cuda.empty_cache()

    mbq_results = {
        "scale": [],
    }


    if reweight:
        model.to_cuda()
        print("Save gradient...")
        # save gradient
        grad_cache = GradCacheHook(vis_masks=vision_mask, cap_masks=caption_mask)        
        grad_cache.register_hooks(layers=layers)
        grad_anchor_key = _select_reweight_grad_anchor(inputs)
        freeze_reweight_params = grad_anchor_key is not None
        print(
            "[MBQ reweight debug]",
            "input_keys=", list(inputs.keys()),
            "grad_anchor_key=", grad_anchor_key,
            "freeze_reweight_params=", freeze_reweight_params,
            "num_params=", getattr(model, "num_params", None),
        )
        trainable_params = []
        if freeze_reweight_params:
            trainable_params = [p for p in model.model.parameters() if p.requires_grad]
            for p in trainable_params:
                p.requires_grad_(False)
            print(f"[MBQ reweight] freeze {len(trainable_params)} parameter tensors; backprop through {grad_anchor_key} only")

        try:
            with torch.enable_grad():
                mini_batch = 1
                total_samples = next(iter(prompt_inputs.values())).shape[0]
                accum_steps = int(total_samples/mini_batch)
                
                for i in tqdm.tqdm(range(0, total_samples, mini_batch), desc="Running gradient calculation..."):
                    mini_inputs = {}
                    for k, v in inputs.items():
                        if isinstance(v, torch.Tensor):
                            value = v[i:i+mini_batch]
                            if freeze_reweight_params and k == grad_anchor_key:
                                value = value.detach().clone().requires_grad_(True)
                            mini_inputs[k] = value
                        else:
                            mini_inputs[k] = v
                    
                    # if i == 0:
                    #     print("[reweight mini debug]",
                    #         "input_ids=", tuple(mini_inputs["input_ids"].shape),
                    #         "pixel_values=", tuple(mini_inputs["pixel_values"].shape),
                    #         "image_grid_thw=", tuple(mini_inputs["image_grid_thw"].shape))
        
                    outputs = model(**mini_inputs)

                    loss = outputs[0]

                    loss = loss / accum_steps
                    loss.backward()
                    model.model.zero_grad(set_to_none=True)
                    del outputs, loss, mini_inputs
                    torch.cuda.empty_cache()
        finally:
            if freeze_reweight_params:
                for p in trainable_params:
                    p.requires_grad_(True)
            model.model.zero_grad(set_to_none=True)

        model.to_cpu()
        grad_avg_dict = grad_cache.get_avg_grad_dict()
        grad_cache.remove_hooks()
        del grad_cache

        attn_list = []
        mlp_list = []

        ## attention_list使用o_proj的梯度信息作为加权数值, mlp_list使用down_proj的梯度信息作为加权数值
        for key_name in grad_avg_dict:
            if "down_" in key_name or "w2" in key_name:
                mlp_list.append(grad_avg_dict[key_name]["vis_avg_grad"] / grad_avg_dict[key_name]["cap_avg_grad"])
            if "o_proj" in key_name or "wo" in key_name:
                attn_list.append(grad_avg_dict[key_name]["vis_avg_grad"] / grad_avg_dict[key_name]["cap_avg_grad"])

        attn_median = np.median(attn_list)
        mlp_median = np.median(mlp_list)


    if distort:
        # assert wa_quant, "We only support distort input in weight-activation quantization!!!"
        print("Use distort input...")
        inps_distort = copy.deepcopy(inps)

    gc.collect()
    torch.cuda.empty_cache()

    # solve layer by layer
    for i in tqdm.tqdm(range(len(layers)), desc="Running MBQ..."):
        layer = layers[i]
        layer = layer.cuda()
        named_linears = get_named_linears(layer)

        # firstly, get input features of all linear layers
        def cache_input_hook(m, x, y, name, feat_dict):
            x = x[0]
            x = x.detach().cpu()
            feat_dict[name].append(x)

        input_feat = defaultdict(list)
        handles = []
        for name in named_linears:
            handles.append(
                named_linears[name].register_forward_hook(
                    functools.partial(cache_input_hook, name=name, feat_dict=input_feat)
                )
            )
        inps = inps.to(next(layer.parameters()).device)  # in case multi-gpu
        # get output as next layer's input

        for k in layer_kwargs:
            if isinstance(layer_kwargs[k], torch.Tensor):
                layer_kwargs[k] = layer_kwargs[k].to(next(layer.parameters()).device)

        # def _info(v):
        #     if v is None:
        #         return "None"
        #     if isinstance(v, torch.Tensor):
        #         return str(tuple(v.shape))
        #     if isinstance(v, (tuple, list)):
        #         return f"{type(v).__name__}(len={len(v)})"
        #     return type(v).__name__

        # keys = ["position_ids", "cache_position", "rope_deltas", "attention_mask", "past_key_values"]

        # if i in (0, 1, 2):  # 只看前几层，避免刷屏
        #     none_keys = [k for k in keys if (k in layer_kwargs and layer_kwargs[k] is None)]
        #     missing_keys = [k for k in keys if k not in layer_kwargs]

        #     print(f"[dbg] layer {i} inps={tuple(inps.shape)} "
        #         f"none_keys={none_keys} missing_keys={missing_keys} "
        #         + " ".join([f"{k}={_info(layer_kwargs.get(k, 'MISSING'))}" for k in keys]))

        out = layer(inps, **layer_kwargs)
        if isinstance(out, (tuple, list)):
            inps = out[0]
        else:
            inps = out
        for h in handles:
            h.remove()
        # now solve for scaling
        input_feat = {k: torch.cat(v, dim=0) for k, v in input_feat.items()}

        # Clear GPU memory
        torch.cuda.empty_cache()

        if reweight:
            scale_reweight_ratio_dict = {}
            for key, value in grad_avg_dict.items():
                item_list = key.split(".")
                if str(i) in item_list:
                    if "wo" in item_list or "o_proj" in item_list:
                        scale_reweight_ratio_dict["attn"] = max((value["vis_avg_grad"] / value["cap_avg_grad"]), attn_median)
                    elif "w2" in item_list or "down_proj" in item_list:
                        scale_reweight_ratio_dict["mlp"] = max((value["vis_avg_grad"] / value["cap_avg_grad"]), mlp_median)
        else:
            scale_reweight_ratio_dict = {
                "attn": None,
                "mlp": None
            }

        if (
            auto_scale
        ):  # if it applies, we should also modify the input_feat with scales
            if not reweight:
                ans_mask = None
                vis_mask = None
            else:
                ans_mask = caption_mask
                vis_mask = vision_mask
            
            if wa_quant:
                if distort: # 逐块（Transformer 块）确认scaling factor, 加入量化扰动
                    scales_list = auto_scale_block_wa_distort(
                        layer,
                        layer_kwargs,
                        w_bit=w_bit,
                        a_bit=a_bit,
                        q_config=q_config,
                        input_feat=input_feat,
                        ans_mask=ans_mask,
                        vis_mask=vis_mask,
                        reweight_ratio_dict=scale_reweight_ratio_dict,
                        q_input=inps_distort,
                        loss_mode=loss_mode
                    )
                else:
                    scales_list = auto_scale_block_wa(
                        layer,
                        layer_kwargs,
                        w_bit=w_bit,
                        a_bit=a_bit,
                        q_config=q_config,
                        input_feat=input_feat,
                        ans_mask=ans_mask,
                        vis_mask=vis_mask,
                        reweight_ratio_dict=scale_reweight_ratio_dict,
                        loss_mode=loss_mode
                    )
            else:
                if distort:
                    scales_list = auto_scale_block_distort(
                        layer,
                        layer_kwargs,
                        w_bit=w_bit,
                        q_config=q_config,
                        input_feat=input_feat,
                        ans_mask=ans_mask,
                        vis_mask=vis_mask,
                        reweight_ratio_dict=scale_reweight_ratio_dict,
                        q_input=inps_distort,
                        loss_mode=loss_mode
                    )
                else:
                    scales_list = auto_scale_block(
                        layer,
                        layer_kwargs,
                        w_bit=w_bit,
                        q_config=q_config,
                        input_feat=input_feat,
                        ans_mask=ans_mask,
                        vis_mask=vis_mask,
                        reweight_ratio_dict=scale_reweight_ratio_dict,
                        loss_mode=loss_mode
                    )

            # apply_scale(layer, scales_list, input_feat_dict=input_feat)
            apply_scale(layers[i], scales_list, input_feat_dict=input_feat)

            if distort:
                # get distort output as next layer's input
                if wa_quant:
                    layer_q = copy.deepcopy(layer)
                    layer_q = layer_q.cuda()
                    named_linears_q = get_named_linears(layer_q)
                    for n, m in named_linears_q.items():
                        new_linear = WALinear.from_float(m, weight_quant="per_channel", act_quant="per_token", w_bit=w_bit, a_bit=a_bit)
                        father_module = get_module_by_name_suffix(layer_q, '.'.join(n.split(".")[:-1]))
                        setattr(father_module, n.split('.')[-1], new_linear)
                        del new_linear, m
                        torch.cuda.empty_cache()
                    
                    inps_distort = _forward_layer_microbatched(
                        layer_q,
                        inps_distort,
                        layer_kwargs,
                        memory_multiplier=32,
                    )
                    del layer_q 
                else:
                    layer_q = copy.deepcopy(layer)
                    layer_q = layer_q.cuda()
                    named_linears_q = get_named_linears(layer_q)
                    for n, m in named_linears_q.items():
                        m.weight.data = pseudo_quantize_tensor(m.weight.data, n_bits=w_bit, **q_config)
                        torch.cuda.empty_cache()
                    inps_distort = _forward_layer_microbatched(
                        layer_q,
                        inps_distort,
                        layer_kwargs,
                        memory_multiplier=32,
                    )
                    del layer_q 

            # append prefix to make names global
            mbq_results["scale"] += append_str_prefix(
                scales_list, get_op_name(model.model, layer) + "."
            )

        # Clear GPU memory
        torch.cuda.empty_cache()

        layer = layer.cpu()
        # Haotian: check activation replacement
        del input_feat
        gc.collect()
        torch.cuda.empty_cache()

    return mbq_results


def apply_mbq(model, mbq_results):
    apply_scale(model, mbq_results["scale"])
