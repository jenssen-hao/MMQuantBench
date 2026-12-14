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

from qmllm.methods.qig.quantize.auto_scale_wa_distort import auto_scale_block_wa_distort
from qmllm.methods.qig.quantize.auto_scale import auto_scale_block, apply_scale
from qmllm.quantization.qlinear import WALinear
from qmllm.quantization.quant_funcs import pseudo_quantize_tensor
from .quantizer import get_module_by_name_suffix


__all__ = ["run_qig"]


class GradCacheHook:
    def __init__(self, vis_masks, cap_masks):
        if vis_masks is None or cap_masks is None:
            raise ValueError("Reweighting requires vision and caption masks")
        self.hooks = []
        self.vis_masks = vis_masks.to(torch.bool).cpu().contiguous()
        self.cap_masks = cap_masks.to(torch.bool).cpu().contiguous()
        self.mask_cache = {}
        self.steps = {}
        self.sum_vis = {}
        self.sum_cap = {}
        self.count = {}

    def _masks_on(self, device):
        if device not in self.mask_cache:
            self.mask_cache[device] = (
                self.vis_masks.to(device, non_blocking=True),
                self.cap_masks.to(device, non_blocking=True),
            )
        return self.mask_cache[device]

    @torch.no_grad()
    def cache_grad_hook(self, module, inp, out, name):
        output_grad = out[0]
        if output_grad is None or output_grad.ndim != 3:
            return
        step = self.steps[name]
        batch_size = output_grad.shape[0]
        end = step + batch_size
        vis_masks, cap_masks = self._masks_on(output_grad.device)
        if end > vis_masks.shape[0]:
            raise RuntimeError(f"Gradient mask cursor overflow for {name}: {end} > {vis_masks.shape[0]}")

        token_grad = output_grad.detach().abs().mean(dim=-1).float()

        def masked_mean(values, masks):
            masks = masks.to(values.dtype)
            return (values * masks).sum(dim=1) / masks.sum(dim=1).clamp_min(1.0)

        vis_avg = masked_mean(token_grad, vis_masks[step:end])
        cap_avg = masked_mean(token_grad, cap_masks[step:end])
        if self.sum_vis[name] is None:
            self.sum_vis[name] = torch.zeros((), device=output_grad.device, dtype=torch.float32)
            self.sum_cap[name] = torch.zeros((), device=output_grad.device, dtype=torch.float32)
        self.sum_vis[name] += vis_avg.sum()
        self.sum_cap[name] += cap_avg.sum()
        self.count[name] += batch_size
        self.steps[name] = end

    def register_hooks(self, layers):
        for n, m in layers.named_modules():
            if isinstance(m, nn.Linear) and any([_ in n for _ in ["wo", "w2", "down_proj", "o_proj", "v_proj", "gate_proj", "up_proj", "w1", "w3"]]):
                name = f"layers.{n}"
                self.steps[name] = 0
                self.sum_vis[name] = None
                self.sum_cap[name] = None
                self.count[name] = 0
                self.hooks.append(
                    m.register_full_backward_hook(
                        functools.partial(self.cache_grad_hook, name=name)
                    )
                )


    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.mask_cache.clear()

    def get_avg_grad_dict(self):
        averages = {}
        for name in self.sum_vis:
            if self.sum_vis[name] is None:
                continue
            averages[name] = {
                "vis_avg_grad": (self.sum_vis[name] / max(self.count[name], 1)).cpu().item(),
                "cap_avg_grad": (self.sum_cap[name] / max(self.count[name], 1)).cpu().item(),
            }
        return averages
    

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
        if hasattr(model.model, "layers"):
            layers = model.model.layers
        else:
            layers = model.model.language_model.layers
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
        model.model.rotary_emb = model.model.rotary_emb.to(device)
        model.model.norm = model.model.norm.to(device)
    elif model.__class__.__name__ == "InternLM2ForCausalLM":
        model.model.tok_embeddings = model.model.tok_embeddings.to(device)
    elif model.__class__.__name__ == "InternVLChatModel":
        language_backbone = model.language_model.model
        if hasattr(language_backbone, "embed_tokens"):
            language_backbone.embed_tokens = language_backbone.embed_tokens.to(device)
        elif hasattr(language_backbone, "tok_embeddings"):
            language_backbone.tok_embeddings = language_backbone.tok_embeddings.to(device)
        else:
            raise AttributeError(
                f"Unsupported InternVL language embedding module: {type(language_backbone)}"
            )
        if hasattr(language_backbone, "rotary_emb"):
            language_backbone.rotary_emb = language_backbone.rotary_emb.to(device)
    elif model.__class__.__name__ == "Qwen2VLForConditionalGeneration":
        if hasattr(model.model, "embed_tokens"):
            model.model.embed_tokens = model.model.embed_tokens.to(device)
        else:
            model.model.language_model.embed_tokens = model.model.language_model.embed_tokens.to(device)
    elif model.__class__.__name__ == "Qwen3VLForConditionalGeneration":
        model.language_model.embed_tokens = model.language_model.embed_tokens.to(device)
        model.language_model.rotary_emb = model.language_model.rotary_emb.to(device)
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


def _extract_hidden_states(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def _slice_batch_value(key, value, start, end, batch_size):
    if isinstance(value, torch.Tensor):
        if key == "position_ids" and value.ndim == 3 and value.shape[1] == batch_size:
            return value[:, start:end]
        if value.ndim > 0 and value.shape[0] == batch_size:
            return value[start:end]
        return value
    if isinstance(value, tuple):
        return tuple(_slice_batch_value(key, item, start, end, batch_size) for item in value)
    if isinstance(value, list):
        return [_slice_batch_value(key, item, start, end, batch_size) for item in value]
    if isinstance(value, dict):
        return {
            child_key: _slice_batch_value(child_key, item, start, end, batch_size)
            for child_key, item in value.items()
        }
    return value


def _slice_batch_kwargs(kwargs, start, end, batch_size):
    return {
        key: _slice_batch_value(key, value, start, end, batch_size)
        for key, value in kwargs.items()
    }


def _auto_micro_batch_size(x, device, memory_multiplier=24):
    device = torch.device(device)
    batch_size = x.shape[0]
    if batch_size <= 1:
        return batch_size, "single-sample", None

    fixed_micro_batch = os.environ.get("QIG_SCALE_BATCH_SIZE")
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

    try:
        memory_fraction = float(os.environ.get("QIG_SCALE_BATCH_MEM_FRACTION", "0.50"))
    except ValueError as exc:
        raise ValueError("QIG_SCALE_BATCH_MEM_FRACTION must be a float") from exc
    memory_fraction = min(max(memory_fraction, 0.05), 0.95)

    sample_bytes = max(1, x[0].numel() * x.element_size())
    budget_bytes = max(int(available_bytes * memory_fraction), 256 * 1024 * 1024)
    micro_batch = budget_bytes // max(1, sample_bytes * memory_multiplier)
    micro_batch = max(1, min(batch_size, int(micro_batch)))
    info = {
        "available_gb": available_bytes / (1024 ** 3),
        "sample_mb": sample_bytes / (1024 ** 2),
        "memory_multiplier": memory_multiplier,
        "memory_fraction": memory_fraction,
    }
    return micro_batch, "auto", info


def _log_micro_batch(context, micro_batch, batch_size, source, info=None):
    if info is None:
        print(f"[QIG micro-batch] {context}: {micro_batch}/{batch_size} ({source})")
    else:
        print(
            f"[QIG micro-batch] {context}: {micro_batch}/{batch_size} ({source}, "
            f"available={info['available_gb']:.2f}GiB, sample={info['sample_mb']:.2f}MiB, "
            f"mult={info['memory_multiplier']}, frac={info['memory_fraction']:.2f})"
        )


def _is_cuda_oom(exc):
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
    return isinstance(exc, oom_cls) or "cuda out of memory" in str(exc).lower()


def _rollback_hook_cache(feat_dict, lengths):
    for key, values in list(feat_dict.items()):
        del values[lengths.get(key, 0):]


def _move_value(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_value(item, device) for item in value)
    if isinstance(value, list):
        return [_move_value(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    return value


def _apply_deepstack(
    hidden_states,
    layer_idx,
    visual_pos_masks,
    deepstack_visual_embeds,
    batch_start=None,
    batch_end=None,
    batch_size=None,
):
    if deepstack_visual_embeds is None or layer_idx >= len(deepstack_visual_embeds):
        return hidden_states
    if visual_pos_masks is None:
        raise ValueError("DeepStack embeddings require visual_pos_masks")
    residual = deepstack_visual_embeds[layer_idx]
    mask = visual_pos_masks
    if batch_start is not None:
        if batch_end is None or batch_size is None:
            raise ValueError("batch_end and batch_size are required when batch_start is set")
        residual = _slice_batch_value("deepstack_visual_embeds", residual, batch_start, batch_end, batch_size)
        mask = _slice_batch_value("visual_pos_masks", mask, batch_start, batch_end, batch_size)
    residual = residual.to(hidden_states.device, hidden_states.dtype)
    if residual.shape != hidden_states.shape:
        raise ValueError(
            f"DeepStack residual shape {tuple(residual.shape)} does not match hidden states "
            f"{tuple(hidden_states.shape)}"
        )
    mask = mask.to(hidden_states.device).unsqueeze(-1)
    return hidden_states + residual * mask


@torch.no_grad()
def run_qig(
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
            raise StopForward

    class StopForward(Exception):
        pass

    # patch layer 0 to catch input and kwargs
    layers[0] = Catcher(layers[0])

    inputs, vision_mask, caption_mask = process_input(prompt_inputs, prompt_kwargs)
    visual_pos_masks = inputs.get("visual_pos_masks")
    deepstack_visual_embeds = inputs.get("deepstack_visual_embeds")

    # model.to_cuda()
    try:
        if torch.cuda.device_count() > 1:
            model.to_cpu()
            inputs = _move_value(inputs, "cpu")
            # inputs = {k: v.to('cpu') if torch.is_tensor(v) else v for k, v in inputs.items()}           
        model(**inputs)
    except StopForward:
        pass

    model.to_cpu()
    layers[0] = layers[0].module  # restore
    inps = inps[0]
    layer_kwargs["use_cache"] = False
    inps = inps.cpu()
    layer_kwargs = _move_value(layer_kwargs, "cpu")

    layers[0] = layers[0].cpu()
    move_embed(model.model, "cpu")

    gc.collect()
    torch.cuda.empty_cache()

    qig_results = {
        "scale": [],
    }

    model.to_cpu()
    if reweight:
        model.to_cuda()
        # save gradient
        grad_cache = GradCacheHook(vis_masks=vision_mask, cap_masks=caption_mask)        
        grad_cache.register_hooks(layers=layers)
        trainable_params = [parameter for parameter in model.model.parameters() if parameter.requires_grad]
        for parameter in trainable_params:
            parameter.requires_grad_(False)

        try:
            with torch.enable_grad():
                mini_batch = 1
                total_samples = prompt_inputs["inputs_embeds"].shape[0]
                accum_steps = max(1, int(total_samples / mini_batch))

                for i in range(0, total_samples, mini_batch):
                    mini_inputs = {
                        key: _slice_batch_value(key, value, i, i + mini_batch, total_samples)
                        for key, value in inputs.items()
                    }
                    mini_inputs["inputs_embeds"] = (
                        mini_inputs["inputs_embeds"].detach().clone().requires_grad_(True)
                    )
                    outputs = model(**mini_inputs)
                    loss = outputs[0] / accum_steps
                    loss.backward()
                    del outputs, loss, mini_inputs
                    torch.cuda.empty_cache()
        finally:
            for parameter in trainable_params:
                parameter.requires_grad_(True)
            model.model.zero_grad(set_to_none=True)

        model.to_cpu()
        grad_avg_dict = grad_cache.get_avg_grad_dict()
        grad_cache.remove_hooks()
        del grad_cache

        attn_list = []
        mlp_list = []

        for key_name in grad_avg_dict:
            if "down_" in key_name or "w2" in key_name:
                mlp_list.append(grad_avg_dict[key_name]["vis_avg_grad"] / max(grad_avg_dict[key_name]["cap_avg_grad"], 1e-12))
            if "o_proj" in key_name or "wo" in key_name:
                attn_list.append(grad_avg_dict[key_name]["vis_avg_grad"] / max(grad_avg_dict[key_name]["cap_avg_grad"], 1e-12))

        attn_median = np.median(attn_list)
        mlp_median = np.median(mlp_list)


    if distort:
        assert wa_quant, "We only support distort input in weight-activation quantization!!!"
        print("Use distort input...")
        inps_distort = copy.deepcopy(inps).cpu()

    gc.collect()
    torch.cuda.empty_cache()

    model.to_cpu()
    # solve layer by layer
    for i in tqdm.tqdm(range(len(layers)), desc="Running QIG..."):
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
        layer_device = next(layer.parameters()).device
        total_samples = inps.shape[0]
        scale_batch_size, mb_source, mb_info = _auto_micro_batch_size(
            inps,
            layer_device,
            memory_multiplier=24,
        )
        _log_micro_batch(
            f"layer-{i} fp forward {layer.__class__.__name__}",
            scale_batch_size,
            total_samples,
            mb_source,
            mb_info,
        )
        next_inps_chunks = []
        # get output as next layer's input
        start = 0
        while start < total_samples:
            end = min(start + scale_batch_size, total_samples)
            hook_lengths = {key: len(value) for key, value in input_feat.items()}
            try:
                inps_b = inps[start:end].to(layer_device)
                kwargs_b = _move_value(
                    _slice_batch_kwargs(layer_kwargs, start, end, total_samples),
                    layer_device,
                )
                layer_output = layer(inps_b, **kwargs_b)
                hidden_states = _extract_hidden_states(layer_output)
                del layer_output
                hidden_states = _apply_deepstack(
                    hidden_states,
                    i,
                    visual_pos_masks,
                    deepstack_visual_embeds,
                    batch_start=start,
                    batch_end=end,
                    batch_size=total_samples,
                )
                next_inps_chunks.append(hidden_states.detach().cpu())
                del hidden_states, inps_b, kwargs_b
                start = end
                torch.cuda.empty_cache()
            except RuntimeError as exc:
                if _is_cuda_oom(exc) and scale_batch_size > 1:
                    _rollback_hook_cache(input_feat, hook_lengths)
                    new_batch_size = max(1, scale_batch_size // 2)
                    print(
                        f"[QIG micro-batch] layer-{i} fp forward OOM retry: "
                        f"{new_batch_size}/{total_samples}",
                        flush=True,
                    )
                    scale_batch_size = new_batch_size
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                raise
        inps = torch.cat(next_inps_chunks, dim=0)
        del next_inps_chunks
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
                        scale_reweight_ratio_dict["attn"] = max((value["vis_avg_grad"] / max(value["cap_avg_grad"], 1e-12)), attn_median)
                    elif "w2" in item_list or "down_proj" in item_list:
                        scale_reweight_ratio_dict["mlp"] = max((value["vis_avg_grad"] / max(value["cap_avg_grad"], 1e-12)), mlp_median)
        else:
            scale_reweight_ratio_dict = {
                "attn": None,
                "mlp": None
            }

        if (
            auto_scale
        ):  # if it applies, we should also modify the input_feat with scales
            module_kwargs_for_scale = layer_kwargs if wa_quant else _move_value(layer_kwargs, layer_device)
            if not reweight:
                ans_mask = None
                vis_mask = None
            else:
                ans_mask = caption_mask
                vis_mask = vision_mask
            
            if wa_quant:
                scales_list = auto_scale_block_wa_distort(
                    layer,
                    module_kwargs_for_scale,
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
                scales_list = auto_scale_block(
                    layer,
                    module_kwargs_for_scale,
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
                    
                    layer_q_device = next(layer_q.parameters()).device
                    total_samples = inps_distort.shape[0]
                    distort_batch_size, mb_source, mb_info = _auto_micro_batch_size(
                        inps_distort,
                        layer_q_device,
                        memory_multiplier=32,
                    )
                    _log_micro_batch(
                        f"layer-{i} distorted forward {layer_q.__class__.__name__}",
                        distort_batch_size,
                        total_samples,
                        mb_source,
                        mb_info,
                    )
                    distorted_chunks = []
                    start = 0
                    while start < total_samples:
                        end = min(start + distort_batch_size, total_samples)
                        try:
                            inps_distort_b = inps_distort[start:end].to(layer_q_device)
                            kwargs_b = _move_value(
                                _slice_batch_kwargs(layer_kwargs, start, end, total_samples),
                                layer_q_device,
                            )
                            distorted_output = layer_q(inps_distort_b, **kwargs_b)
                            distorted_hidden = _extract_hidden_states(distorted_output)
                            distorted_hidden = _apply_deepstack(
                                distorted_hidden,
                                i,
                                visual_pos_masks,
                                deepstack_visual_embeds,
                                batch_start=start,
                                batch_end=end,
                                batch_size=total_samples,
                            )
                            distorted_chunks.append(distorted_hidden.detach().cpu())
                            del distorted_output, distorted_hidden, inps_distort_b, kwargs_b
                            start = end
                            torch.cuda.empty_cache()
                        except RuntimeError as exc:
                            if _is_cuda_oom(exc) and distort_batch_size > 1:
                                new_batch_size = max(1, distort_batch_size // 2)
                                print(
                                    f"[QIG micro-batch] layer-{i} distorted forward OOM retry: "
                                    f"{new_batch_size}/{total_samples}",
                                    flush=True,
                                )
                                distort_batch_size = new_batch_size
                                gc.collect()
                                torch.cuda.empty_cache()
                                continue
                            raise
                    inps_distort = torch.cat(distorted_chunks, dim=0)
                    del distorted_chunks
                    del layer_q

            # append prefix to make names global
            qig_results["scale"] += append_str_prefix(
                scales_list, get_op_name(model.model, layer) + "."
            )
            del module_kwargs_for_scale

        # Clear GPU memory
        torch.cuda.empty_cache()

        layer = layer.cpu()
        # Haotian: check activation replacement
        del input_feat
        gc.collect()
        torch.cuda.empty_cache()

    return qig_results


def apply_qig(model, qig_results):
    apply_scale(model, qig_results["scale"])
