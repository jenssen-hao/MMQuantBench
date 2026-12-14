# coding=utf-8 
# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#   http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
from models.int_llama_layer import QuantLlamaDecoderLayer
from models.int_llama_layer_v2 import QuantLlamaDecoderLayerV2
from models.int_opt_layer import QuantOPTDecoderLayer
from models.int_falcon_layer import QuantFalconDecoderLayer
from models.int_minicpm_layer import QuantMiniCPMDecoderLayerV2
from quantize.int_linear import QuantLinear
from contextlib import nullcontext
import copy
import math
import utils
import os
import pdb
import gc
import numpy as np
from accelerate.utils import named_module_tensors, set_module_tensor_to_device
import types

from quantize.utils import (let_parameters, lwc_parameters, get_mas_parameters,
                            mas_state_dict, register_scales_and_zeros, smooth_and_quant_temporary, truncate_scale,
                            smooth_and_quant_inplace, clear_temp_variable, set_quant_state, reuse_scale)
try:
    import auto_gptq.nn_modules.qlinear.qlinear_cuda as qlinear_cuda
    import auto_gptq.nn_modules.qlinear.qlinear_triton as qlinear_triton
except:
    print("auto_gptq is required for real quantization")
import transformers


def get_qwen_vl_core(model):
    """Get the inner VL model that has .language_model and .visual attributes.

    Qwen*VLForConditionalGeneration wraps Qwen*VLModel as model.model;
    if we already have the inner model (e.g. Omni thinker), return as-is.
    """
    if hasattr(model, 'language_model'):
        return model
    return model.model


def install_qwen3_multimodal_mask_hook(core):
    """Install a forward pre-hook on language_model so that during whole-model
    generate(), visual_pos_masks is converted to MASQuant's (audio, vision, text)
    mask tuple and stored on each quant decoder layer.

    Without this, QuantLinear falls back to all_in_one scale during inference,
    wasting the per-modality scales learned during training.
    """
    lm_module = core.language_model
    hidden_size = lm_module.config.hidden_size

    def _propagate_mask_hook(module, args_tuple, kwargs):
        vpm = kwargs.get('visual_pos_masks', None)
        mask = None
        if vpm is not None:
            vision = vpm.unsqueeze(-1).expand(-1, -1, hidden_size).to(vpm.device)
            text = (~vpm).unsqueeze(-1).expand(-1, -1, hidden_size).to(vpm.device)
            mask = (None, vision, text)
        for layer in module.layers:
            layer._mas_multi_modal_mask = mask

    return lm_module.register_forward_pre_hook(_propagate_mask_hook, with_kwargs=True)


def is_internvl_model_name(model_name):
    return "internvl" in str(model_name).lower()


def get_internvl_layers(model):
    return model.language_model.model.layers


def get_internvl_llm_config(model):
    return model.language_model.config


def _build_internvl_multi_modal_mask(model, input_ids):
    if input_ids is None:
        return None
    img_context_token_id = getattr(model, "img_context_token_id", None)
    if img_context_token_id is None:
        return None
    hidden_size = get_internvl_llm_config(model).hidden_size
    vision_token_mask = input_ids == img_context_token_id
    text_token_mask = ~vision_token_mask
    vision_mask = vision_token_mask.unsqueeze(-1).expand(-1, -1, hidden_size)
    text_mask = text_token_mask.unsqueeze(-1).expand(-1, -1, hidden_size)
    return (None, vision_mask, text_mask)


def _set_internvl_multi_modal_mask(model, input_ids):
    mask = _build_internvl_multi_modal_mask(model, input_ids)
    for layer in get_internvl_layers(model):
        layer._mas_multi_modal_mask = mask
    return mask


def install_internvl_multimodal_mask_hook(model):
    """Propagate InternVL <IMG_CONTEXT> masks to quant decoder layers.

    InternVL injects visual embeddings into the LLM at <IMG_CONTEXT> positions
    before calling language_model.generate(inputs_embeds=...). The LLM no longer
    sees input_ids, so MASQuant has to capture the mask at the outer model.
    """

    def _forward_pre_hook(module, args_tuple, kwargs):
        input_ids = kwargs.get("input_ids", None)
        if input_ids is None and len(args_tuple) > 1:
            input_ids = args_tuple[1]
        _set_internvl_multi_modal_mask(module, input_ids)

    hook_handle = model.register_forward_pre_hook(_forward_pre_hook, with_kwargs=True)

    if not hasattr(model, "_masquant_original_generate"):
        model._masquant_original_generate = model.generate

        def _generate_with_masquant_mask(self, *args, **kwargs):
            input_ids = kwargs.get("input_ids", None)
            if input_ids is None and len(args) > 1:
                input_ids = args[1]
            _set_internvl_multi_modal_mask(self, input_ids)
            return self._masquant_original_generate(*args, **kwargs)

        model.generate = types.MethodType(_generate_with_masquant_mask, model)

    return hook_handle


def get_named_linears(module):
    return {name: m for name, m in module.named_modules() if isinstance(m, QuantLinear)}


def has_meta_tensor(module):
    return any(tensor.device.type == "meta" for _, tensor in named_module_tensors(module, recurse=True))


def materialize_accelerate_module(module, device):
    """Load an accelerate-dispatched/offloaded module onto device for layerwise quantization.

    MASQuant trains one decoder layer at a time, while device_map='auto' may leave
    CPU/disk-offloaded modules as meta tensors. Calling module.to(device) on such
    modules is invalid, so we ask the existing accelerate hooks for their lazy
    weights and copy only this module's tensors to the training device.
    """
    for child in module.modules():
        hook = getattr(child, "_hf_hook", None)
        if hook is None:
            continue
        weights_map = getattr(hook, "weights_map", None)
        if weights_map is None:
            continue
        for name, tensor in named_module_tensors(
            child,
            include_buffers=getattr(hook, "offload_buffers", False),
            recurse=getattr(hook, "place_submodules", False),
            remove_non_persistent=True,
        ):
            if tensor.device.type == "meta":
                value = weights_map[name]
                set_module_tensor_to_device(
                    child,
                    name,
                    device,
                    value=value,
                    dtype=getattr(value, "dtype", None),
                )
    if has_meta_tensor(module):
        missing = [name for name, tensor in named_module_tensors(module, recurse=True) if tensor.device.type == "meta"]
        raise RuntimeError(f"Failed to materialize accelerate-dispatched module. Meta tensors: {missing[:8]}")
    return module


def move_layer_for_masquant(layer, device):
    if has_meta_tensor(layer):
        return materialize_accelerate_module(layer, device)
    return layer.to(device)


def add_new_module(name, original_module, added_module):
    levels = name.split('.')
    if len(levels) > 1:
        mod_ = original_module
        for l_idx in range(len(levels)-1):
            if levels[l_idx].isdigit():
                mod_ = mod_[int(levels[l_idx])]
            else:
                mod_ = getattr(mod_, levels[l_idx])
        setattr(mod_, levels[-1], added_module)
    else:
        setattr(original_module, name, added_module)     


def compute_sqnr_simple(original, quantized):
    original = original.float()
    quantized = quantized.float()
    error = original - quantized
    signal_power = torch.mean(original ** 2)
    noise_power = torch.mean(error ** 2)
    sqnr = 10 * torch.log10(signal_power / noise_power)
    
    return sqnr.item()

def compute_sqnr_simple_multimodal(original, quantized, multi_modal_mask=None):
    (audio_mask, image_mask, text_mask) = multi_modal_mask
    
    original_text = original.float() * text_mask
    original_vision = original.float() * image_mask

    quantized_text = quantized.float() * text_mask
    quantized_vision = quantized.float() * image_mask

    quant_error_text = original_text - quantized_text
    quant_error_vision = original_vision - quantized_vision
    
    signal_power_text = torch.mean(original_text ** 2)
    signal_power_vision = torch.mean(original_vision ** 2)
        
    noise_power_text = torch.mean(quant_error_text ** 2)
    noise_power_vision = torch.mean(quant_error_vision ** 2)
    
    sqnr_text = 10 * torch.log10(signal_power_text / noise_power_text)
    sqnr_vision = 10 * torch.log10(signal_power_vision / noise_power_vision)

    sqnr = sqnr_text + sqnr_vision * 0.5

    if audio_mask is not None:
        original_audio = original.float() * audio_mask
        quantized_audio = quantized.float() * audio_mask
        quant_error_audio = original_audio - quantized_audio
        signal_power_audio = torch.mean(original_audio ** 2)
        noise_power_audio = torch.mean(quant_error_audio ** 2)
        sqnr_audio = 10 * torch.log10(signal_power_audio / noise_power_audio)
        sqnr += sqnr_audio
    
    return sqnr.item()

def check_gradient(model):
    for name, param in model.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(f"NaN gradient in {name}")
                return False
            if torch.isinf(param.grad).any():
                print(f"Inf gradient in {name}")
                return False
    return True


def get_grad_info_ratio(grad_info, layer_key, numerator_key, default):
    if grad_info is None:
        return default

    layer_grad = grad_info.get(layer_key)
    if layer_grad is None:
        return default

    numerator = layer_grad.get(numerator_key)
    denominator = layer_grad.get('cap_avg_grad')
    if numerator is None or denominator is None:
        return default

    if torch.is_tensor(numerator):
        numerator = numerator.item()
    if torch.is_tensor(denominator):
        denominator = denominator.item()

    if denominator == 0:
        return default
    return numerator / denominator


def unwrap_layer_output(output):
    """Handle both tuple returns (Qwen2.5-VL etc.) and tensor returns (Qwen3-VL upstream)."""
    return output[0] if isinstance(output, tuple) else output


def apply_deepstack(hidden_states, layer_idx, sample_idx, visual_pos_masks_cache, deepstack_visual_embeds_cache):
    """Apply Qwen3-VL DeepStack visual feature injection after a decoder layer.

    In Qwen3-VL, the visual encoder produces intermediate features (at deepstack_visual_indexes)
    that are residually added to the text decoder hidden states of the first N layers.
    """
    if not visual_pos_masks_cache or sample_idx >= len(visual_pos_masks_cache):
        return hidden_states
    vpm = visual_pos_masks_cache[sample_idx]
    ds_embeds = deepstack_visual_embeds_cache[sample_idx]
    if vpm is None or ds_embeds is None or layer_idx >= len(ds_embeds):
        return hidden_states
    vpm = vpm.to(hidden_states.device)
    emb = ds_embeds[layer_idx].to(hidden_states.device, hidden_states.dtype)
    hidden_states = hidden_states.clone()
    hidden_states[vpm, :] += emb
    return hidden_states

def masquant(
    lm,
    args,
    dataloader,
    act_scales,
    logger=None,
    grad_info = None
):
    logger.info("Starting ...")
    
    # move embedding layer and first layer to target device
    model = lm.model
    dev = lm.device
    is_internvl = is_internvl_model_name(args.model)

    if 'Qwen2.5-Omni' in args.model:
        use_cache = model.config.text_config.use_cache
        model.config.text_config.use_cache = False
    elif 'Qwen3-VL' in args.model:
        use_cache = model.config.text_config.use_cache
        model.config.text_config.use_cache = False
    elif is_internvl:
        use_cache = get_internvl_llm_config(model).use_cache
        get_internvl_llm_config(model).use_cache = False
    elif 'MiniCPM' in args.model or 'llama' in args.model:
        use_cache = model.config.use_cache
        model.config.use_cache = False

    is_llama = False
    if "minicpm" in args.net.lower():
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        # MiniCPM 不需要移动 rotary_emb，因为它在 QuantMiniCPMAttentionV2 中创建
        
        print(f"当前使用 MiniCPM 模型，使用 QuantMiniCPMDecoderLayerV2")
        DecoderLayer = QuantMiniCPMDecoderLayerV2
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1"
        }
        layer_name_prefix = "model.layers"
    elif "llama" in args.net.lower():
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        if transformers.__version__ == "4.31.0":
            print("当前 transformers 版本是 4.31.0, 使用旧的构造函数")
            DecoderLayer = QuantLlamaDecoderLayer
        else:
            print(f"当前 transformers 版本是 {transformers.__version__}， 使用新的构造函数")     
            DecoderLayer = QuantLlamaDecoderLayerV2   
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1"
        }
        layer_name_prefix = "model.layers"
    elif "opt" in args.net.lower():
        layers = model.model.decoder.layers
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
        if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
            model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
        if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.to(dev)
        DecoderLayer = QuantOPTDecoderLayer
        pairs = {
            "q_proj":"qkv",
            "out_proj":"out",
            "fc1":"fc1"
        }
        layer_name_prefix = "model.decoder.layers"
    elif "falcon" in args.net.lower():
        layers = model.transformer.h
        model.transformer.word_embeddings.to(dev)
        model.transformer.ln_f.to(dev)
        model.lm_head.to(dev)
        DecoderLayer = QuantFalconDecoderLayer
        layer_name_prefix = "model.transformer.h"
    elif 'mixtral' in args.net.lower():
        is_llama = True   # same to llama except ffn
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        layer_name_prefix = "model.layers"
    elif 'Qwen2.5-Omni' in args.model:
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        model.visual = model.visual.to(dev)
        model.visual.rotary_pos_emb = model.visual.rotary_pos_emb.to(dev)
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
        model.audio_tower = model.audio_tower.to(dev)
        
        for layer in model.model.layers:
            layer.self_attn.rotary_emb = layer.self_attn.rotary_emb.to(dev)

        from models.int_qwen_omni_layer import QuantQwenDecoderLayerV2

        DecoderLayer = QuantQwenDecoderLayerV2
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1",
            # "down_proj": "fc2"
        }
        layer_name_prefix = "model.layers"
    elif is_internvl:
        is_llama = True
        layers = get_internvl_layers(model)

        from models.int_internvl_qwen3_layer import QuantInternVLQwen3DecoderLayer

        DecoderLayer = QuantInternVLQwen3DecoderLayer
        pairs = {
            "q_proj": "qkv",
            "o_proj": "out",
            "up_proj": "fc1",
        }
        layer_name_prefix = "language_model.model.layers"
    elif 'Qwen3-VL' in args.model:
        is_llama = True
        core = get_qwen_vl_core(model)
        layers = core.language_model.layers

        if args.batch_size != 1:
            raise ValueError("Qwen3-VL DeepStack cache currently requires batch_size=1")

        from models.int_qwen3_vl_layer import QuantQwen3VLDecoderLayer

        DecoderLayer = QuantQwen3VLDecoderLayer
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1",
        }
        layer_name_prefix = "model.language_model.layers"
    elif 'Qwen2.5-VL' in args.model:
        is_llama = True
        core = get_qwen_vl_core(model)
        layers = core.language_model.layers
        core.language_model.embed_tokens = core.language_model.embed_tokens.to(dev)
        core.language_model.norm = core.language_model.norm.to(dev)
        core.visual = core.visual.to(dev)
        core.visual.rotary_pos_emb = core.visual.rotary_pos_emb.to(dev)
        core.language_model.rotary_emb = core.language_model.rotary_emb.to(dev)
        
        for layer in core.language_model.layers:
            layer.self_attn.rotary_emb = layer.self_attn.rotary_emb.to(dev)

        from models.int_qwen_vl_layer import QuantQwenDecoderLayerV2

        DecoderLayer = QuantQwenDecoderLayerV2
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1",
            # "down_proj": "fc2"
        }
        layer_name_prefix = "model.language_model.layers"        
    else:
        raise ValueError("Only support for opt/llama/Llama-2/falcon/mixtral now")
    
    if 'Qwen3-VL' not in args.model and not (is_internvl and has_meta_tensor(layers[0])):
        layers[0] = layers[0].to(dev)
    # 关于数据类型的说明：模型是用 float16 来 load 的，那么权重和激活也就是 float16 的，但是scale 是 float64，所以权重乘以 scale 的时候，要转换成 float64 再乘，结果再转换成 float16，激活也是同样的逻辑:
    # ws = (w.to(torch.float64) * S).to(torch.float16) ; xs = (x.to(torch.float64) / S).to(torch.float16) ; y = ws * xs + bias
    if args.deactive_amp and args.epochs>0:
        dtype = torch.bfloat16
        traincast = nullcontext
    else:
        dtype = torch.bfloat16
        traincast = torch.cuda.amp.autocast
    inps = []
    cache = {"i": 0}
    position_ids_cache = []
    attention_mask_cache = []
    position_embeddings_cache = []
    multi_modal_mask_cache = []
    visual_pos_masks_cache = []
    deepstack_visual_embeds_cache = []
        
    # catch the first layer input
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.is_llama = False
            self.attention_type = getattr(module, "attention_type", "full_attention")

        def forward(self, inp, **kwargs):
            # For MiniCPM, manually create multi_modal_mask if not present
            if 'multi_modal_mask' not in kwargs and 'MiniCPM' in args.model:
                # MiniCPM uses <image> tokens (id might vary)
                # We need to create the mask based on input shape
                # Since MiniCPM processes vision through resampler before LLM,
                # we assume all vision tokens come first, then text tokens
                # For now, create a dummy mask that treats everything as text
                # This will be replaced with proper mask generation
                batch_size, seq_len, hidden_dim = inp.shape if inp.dim() == 3 else (1, inp.shape[0], inp.shape[1])
                device = inp.device
                
                # Create masks: for MiniCPM without explicit image token ids,
                # we set all tokens as text (conservative approach)
                # TODO: Improve this by detecting actual image token positions
                image_mask = torch.zeros((batch_size, seq_len, hidden_dim), dtype=torch.bool, device=device)
                all_true = torch.ones((batch_size, seq_len, hidden_dim), dtype=torch.bool, device=device)
                text_mask = all_true & ~image_mask
                audio_mask = None
                
                multi_modal_mask_cache.append((audio_mask, image_mask, text_mask))
                kwargs['multi_modal_mask'] = (audio_mask, image_mask, text_mask)
            elif 'multi_modal_mask' in kwargs:
                multi_modal_mask_cache.append(kwargs['multi_modal_mask'])
            
            if torch.isnan(inp).any():
                import pdb;pdb.set_trace()
            inps.append(inp.squeeze(0))
            cache["i"] += 1
            if 'position_embeddings' in kwargs:
                position_embeddings_cache.append(kwargs["position_embeddings"])
            attention_mask_cache.append(kwargs["attention_mask"])
            if self.is_llama:
                position_ids_cache.append(kwargs["position_ids"])
            raise ValueError

    layers[0] = Catcher(layers[0])
    layers[0].is_llama = is_llama

    # Capture DeepStack features for Qwen3-VL (visual encoder intermediate features
    # injected into the first N text decoder layers)
    _ds_hook_handle = None
    if 'Qwen3-VL' in args.model:
        _lm_module = get_qwen_vl_core(model).language_model
        if _lm_module is not None:
            def _capture_deepstack_pre_hook(module, args_tuple, kwargs):
                vpm = kwargs.get('visual_pos_masks', None)
                dve = kwargs.get('deepstack_visual_embeds', None)
                if vpm is not None:
                    visual_pos_masks_cache.append(vpm.detach().cpu())
                else:
                    visual_pos_masks_cache.append(None)
                if dve is not None:
                    deepstack_visual_embeds_cache.append([e.detach().cpu() for e in dve])
                else:
                    deepstack_visual_embeds_cache.append(None)

            _ds_hook_handle = _lm_module.register_forward_pre_hook(
                _capture_deepstack_pre_hook, with_kwargs=True
            )

    with torch.no_grad():
        if args.epochs > 0:
            for batch in dataloader:
                if cache["i"] >= args.nsamples:
                    break
                try:
                    if 'Qwen3-VL' in args.model or 'Qwen2.5-Omni' in args.model or 'Qwen2.5-VL' in args.model or is_internvl:
                        inputs = {k: v.to(dev) for k, v in batch.items()}
                        if 'Qwen3-VL' in args.model and 'input_ids' in inputs:
                            hidden_size = model.config.text_config.hidden_size
                            if 'mm_token_type_ids' in inputs:
                                mm_types = inputs['mm_token_type_ids']
                                vision_token_mask = (mm_types == 1) | (mm_types == 2)
                            else:
                                input_ids = inputs['input_ids']
                                image_token_id = model.config.image_token_id
                                video_token_id = model.config.video_token_id
                                vision_token_mask = (input_ids == image_token_id) | (input_ids == video_token_id)
                            text_token_mask = ~vision_token_mask
                            vision_mask_3d = vision_token_mask.unsqueeze(-1).expand(-1, -1, hidden_size).to(dev)
                            text_mask_3d = text_token_mask.unsqueeze(-1).expand(-1, -1, hidden_size).to(dev)
                            multi_modal_mask_cache.append((None, vision_mask_3d, text_mask_3d))
                        elif is_internvl and 'input_ids' in inputs:
                            mask = _build_internvl_multi_modal_mask(model, inputs['input_ids'])
                            if mask is not None:
                                mask = tuple(m.to(dev) if m is not None else None for m in mask)
                                multi_modal_mask_cache.append(mask)
                        model(**inputs)
                    elif 'MiniCPM' in args.model:
                        inputs = {k: v.to(dev) for k, v in batch.items()}
                        model(**inputs)
                    else:                
                        model(batch["input_ids"].to(dev), batch['attention_mask'])
                except ValueError:
                    pass
    # remove deepstack hook after capturing
    if _ds_hook_handle is not None:
        _ds_hook_handle.remove()

    # move embedding layer and first layer to cpu
    layers[0] = layers[0].module
    if ('Qwen3-VL' not in args.model and not is_internvl) or not has_meta_tensor(layers[0]):
        layers[0] = layers[0].cpu()
    if "llama" in args.net.lower() or "mixtral" in args.net.lower() or 'qwen' in args.net.lower() or 'minicpm' in args.net.lower() or is_internvl:
        if is_internvl:
            llm_model = model.language_model.model
            if not has_meta_tensor(llm_model.embed_tokens):
                llm_model.embed_tokens = llm_model.embed_tokens.cpu()
            if not has_meta_tensor(llm_model.norm):
                llm_model.norm = llm_model.norm.cpu()
        elif 'Qwen3-VL' in args.model or 'Qwen2.5-VL' in args.model:
            _core = get_qwen_vl_core(model)
            if 'Qwen3-VL' not in args.model:
                _core.language_model.embed_tokens = _core.language_model.embed_tokens.cpu()
                _core.language_model.norm = _core.language_model.norm.cpu()
        else:
            model.model.embed_tokens = model.model.embed_tokens.cpu()
            model.model.norm = model.model.norm.cpu()
    elif "opt" in args.net.lower():
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
        if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
            model.model.decoder.project_out = model.model.decoder.project_out.cpu()
        if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    elif 'falcon' in args.model:
        model.transformer.word_embeddings =  model.transformer.word_embeddings.cpu()
    else:
        raise ValueError("Only support for opt/llama/Llama-2/falcon/mixtral now")
    torch.cuda.empty_cache()

    # same input of first layer for fp model and quant model
    quant_inps = inps
    fp_inps = copy.deepcopy(inps)   # take output of fp model as input
    fp_inps_2 = copy.deepcopy(inps) if args.aug_loss else None # take output of quantization model as input

    loss_func = torch.nn.MSELoss()

    if args.resume:
        mas_parameters = torch.load(args.resume)
    else:
        mas_parameters = {}
    
    for i in range(len(layers)):
        logger.info(f"=== Start quantize layer {i} ===")
        layer = move_layer_for_masquant(layers[i], dev)
        if "mixtral" in args.net.lower():  
            # for mixtral, we only leverage lwc, which can be achieve by simply replace Linear with QuantLinear
            qlayer = copy.deepcopy(layer)
            for name, module in qlayer.named_modules():
                if isinstance(module,torch.nn.Linear) and not "gate" in name:       # do not quantize gate
                    quantlinear = QuantLinear(module, args.weight_quant_params, args.act_quant_params)
                    add_new_module(name, qlayer, quantlinear)    
        else:
            if 'Qwen2.5-Omni' in args.model:
                qlayer = DecoderLayer(lm.model.config.text_config, layer, args, layer_idx=i)
            elif 'Qwen3-VL' in args.model:
                qlayer = DecoderLayer(lm.model.config.text_config, layer, args, layer_idx=i)
            elif is_internvl:
                qlayer = DecoderLayer(get_internvl_llm_config(lm.model), layer, args, layer_idx=i)
            elif 'MiniCPM' in args.model:
                qlayer = DecoderLayer(lm.model.config, layer, args, layer_idx=i)
            elif "llama" in args.net.lower():
                qlayer = DecoderLayer(lm.model.config, layer, args)
            elif 'Qwen2.5-VL' in args.model:
                qlayer = DecoderLayer(lm.model.config, layer, args, layer_idx=i)
        qlayer = qlayer.to(dev)

        # obtain output of full-precision model
        set_quant_state(qlayer, weight_quant=False, act_quant=False)
        if args.epochs > 0:
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=dtype):
                    for j in range(args.nsamples):
                        if len(position_embeddings_cache) and len(multi_modal_mask_cache):
                            fp_inps[j] = unwrap_layer_output(qlayer(fp_inps[j].unsqueeze(0) if fp_inps[j].dim() == 2 else fp_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j], multi_modal_mask=multi_modal_mask_cache[j]))
                        elif len(position_embeddings_cache):
                            fp_inps[j] = unwrap_layer_output(qlayer(fp_inps[j].unsqueeze(0) if fp_inps[j].dim() == 2 else fp_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j]))
                        else:
                            fp_inps[j] = unwrap_layer_output(qlayer(fp_inps[j].unsqueeze(0) if fp_inps[j].dim() == 2 else fp_inps[j], attention_mask=attention_mask_cache[j]))
                        
                        if torch.isnan(fp_inps[j]).any() == True:
                            import pdb;pdb.set_trace()
                        
                        if args.aug_loss:
                            if len(position_embeddings_cache) and len(multi_modal_mask_cache):
                                fp_inps_2[j] = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j], multi_modal_mask=multi_modal_mask_cache[j]))
                            elif len(position_embeddings_cache):
                                fp_inps_2[j] = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j]))
                            else:
                                fp_inps_2[j] = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask_cache[j]))
        # init smooth parameters
        set_quant_state(qlayer, weight_quant=True, act_quant=True)  # weight will be manually quantized before forward
        qlayer.let = args.let
        use_shift = True 
        if is_llama or args.abits == 16:
            use_shift = False                   # deactivate channel-wise shifting for llama model and weight-only quantization
        if args.let and args.resume is None:
            for name,module in qlayer.named_modules():
                if isinstance(module, QuantLinear):
                    for key in pairs.keys():
                        if key in name:
                            act_all_in_one = act_scales[f"{layer_name_prefix}.{i}.{name}.all_in_one_scale"].to(device=dev, dtype=dtype).clamp(min=1e-5)
                            act_text = act_scales[f"{layer_name_prefix}.{i}.{name}.text_scale"].to(device=dev, dtype=dtype).clamp(min=1e-5)
                            act_audio = act_scales[f"{layer_name_prefix}.{i}.{name}.audio_scale"].to(device=dev, dtype=dtype).clamp(min=1e-5)
                            act_vision = act_scales[f"{layer_name_prefix}.{i}.{name}.vision_scale"].to(device=dev, dtype=dtype).clamp(min=1e-5)
                            weight = module.weight.abs().max(dim=0)[0].clamp(min=1e-5)
                            scale_all_in_one = (act_all_in_one.pow(args.alpha)/weight.pow(1-args.alpha)).clamp(min=1e-5)
                            scale_text = (act_text.pow(args.alpha)/weight.pow(1-args.alpha)).clamp(min=1e-5)
                            scale_audio = (act_audio.pow(args.alpha)/weight.pow(1-args.alpha)).clamp(min=1e-5)
                            alpha_vision = args.alpha #0.75
                            scale_vision = (act_vision.pow(alpha_vision)/weight.pow(1-alpha_vision)).clamp(min=1e-5)
                            print(f'register scales for {layer_name_prefix}.{i}.{name}')
                            
                            with torch.no_grad(): 
                                module.all_in_one_smooth_scale.data.copy_(scale_all_in_one)
                                module.text_smooth_scale.data.copy_(scale_text)
                                module.audio_smooth_scale.data.copy_(scale_audio)
                                module.vision_smooth_scale.data.copy_(scale_vision)
                                                            
                            # 考虑到 vision token 的激活range 相对 text 的大很多，所以 vision 的 scale 也相应要比 text 的 scale alpha 大一些，通过搜索的方式找到更合适的 scale 方法
                            # 0.5 每次增加 0.01 的方式，增加到 0.8，找到一个 loss 最低的 alpha 作为初始值
                            if args.epochs > 0 and args.auto_alpha :
                                alpha_vision_min = args.alpha
                                alpha_vision_max = 0.8
                                alpha_vision_step = 0.01                                
                                alpha_vision = alpha_vision_min
                                max_sqnr_sample_count = 1
                                sqnr_max = 0
                                best_alpha = alpha_vision_min
                                fp_out = []
                                for j in range(args.nsamples):
                                    fp_out_tmp = unwrap_layer_output(layers[i](quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j]))
                                    fp_out.append(fp_out_tmp)
                                    if j >= max_sqnr_sample_count:
                                        break            

                                for alpha_vision in np.arange(alpha_vision_min, alpha_vision_max + alpha_vision_step/2, alpha_vision_step):
                                    # 先应用当前的alpha
                                    scale_vision = (act_vision.pow(alpha_vision)/weight.pow(1-alpha_vision)).clamp(min=1e-5)
                                    with torch.no_grad(): 
                                        module.vision_smooth_scale.data.copy_(scale_vision)
                                    reuse_scale(qlayer, args)
                                    
                                    # 开始统计哪个 alpha 比较好
                                    sqnr_quant = 0
                                    for j in range(args.nsamples):
                                        quant_out = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j], multi_modal_mask=multi_modal_mask_cache[j]))

                                        sqnr_quant += compute_sqnr_simple(fp_out[j], quant_out)
                                        # print(f'sqnr_quant_{j}:  {sqnr_quant}, sqnr_max:  {sqnr_max}, quant_out: {quant_out.mean()}, fp_out: {fp_out[j].mean()}')
                                        if j >= max_sqnr_sample_count:
                                            break
                                    # print(f"alpha_vision 当前值: {alpha_vision}, sqnr_max: {sqnr_max}, sqnr_quant: {sqnr_quant}")
                                    if sqnr_quant > sqnr_max:
                                        best_alpha = alpha_vision
                                        sqnr_max = sqnr_quant
                                        # print(f'find new alpha: {best_alpha}')
                                print(f'{layer_name_prefix}.{i}.{name} best_alpha for vision: {best_alpha} ')
                                # 将最好的alpha应用到训练的初始化值
                                scale_vision = (act_vision.pow(best_alpha)/weight.pow(1-best_alpha)).clamp(min=1e-5)
                                with torch.no_grad(): 
                                    module.vision_smooth_scale.data.copy_(scale_vision)
                                reuse_scale(qlayer, args)
                            # 根据实际的 loss 来选择是使用三模态的 scale 还是单模态的 scale 来进行初始化.
                            if args.epochs > 0 and args.auto_scale :
                                reuse_scale(qlayer, args)
                                max_sqnr_sample_count = 10
                                sqnr_split = 0
                                sqnr_merged = 0
                                fp_out = []
                                for j in range(args.nsamples):
                                    fp_out_tmp = unwrap_layer_output(layers[i](quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j]))
                                    fp_out.append(fp_out_tmp)
                                    if j >= max_sqnr_sample_count:
                                        break                                
                                # 先计算三模态的sqnr
                                for j in range(args.nsamples):
                                    quant_out = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j], multi_modal_mask=multi_modal_mask_cache[j]))
                                    sqnr_split += compute_sqnr_simple_multimodal(fp_out[j], quant_out, multi_modal_mask=multi_modal_mask_cache[j])
                                    if j >= max_sqnr_sample_count:
                                        break
                                # 再计算统一模态的sqnr， 注意需要先修改 scale 为统一模态的值.
                                with torch.no_grad(): 
                                    module.text_smooth_scale.data.copy_(scale_all_in_one)
                                    module.audio_smooth_scale.data.copy_(scale_all_in_one)
                                    module.vision_smooth_scale.data.copy_(scale_all_in_one)                                
                                for j in range(args.nsamples):
                                    quant_out = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j], multi_modal_mask=multi_modal_mask_cache[j]))
                                    sqnr_merged += compute_sqnr_simple_multimodal(fp_out[j], quant_out, multi_modal_mask=multi_modal_mask_cache[j])
                                    if j >= max_sqnr_sample_count:
                                        break

                                # 如果是三模态的 sqnr更大，则表明三模态scale 对这一层更加友好，那么就将 scale 复原成三模态的值
                                print(f'--->>>> sqnr_split: {sqnr_split}, sqnr_merged: {sqnr_merged} ')
                                if sqnr_split > sqnr_merged:
                                    print(f'{layer_name_prefix}.{i}.{name} 使用三模态的 scale 来进行初始化.')
                                    with torch.no_grad(): 
                                        module.all_in_one_smooth_scale.data.copy_(scale_all_in_one)
                                        module.text_smooth_scale.data.copy_(scale_text)
                                        module.audio_smooth_scale.data.copy_(scale_audio)
                                        module.vision_smooth_scale.data.copy_(scale_vision)                                
                                else:
                                    print(f'{layer_name_prefix}.{i}.{name} 使用统一模态的 scale 来进行初始化.')


        if args.resume:
            qlayer.load_state_dict(mas_parameters[i], strict=False)
        

        if args.epochs > 0:
            # 先调用 reuse_scale 来设置参数共享，然后再创建优化器
            reuse_scale(qlayer, args)
            
            # create optimizer
            optimizer = torch.optim.AdamW(
                [{"params":let_parameters(qlayer, use_shift),"lr":args.let_lr}],weight_decay=args.wd)            
            # loss_scaler = utils.NativeScalerWithGradNormCount()
            loss_scaler = utils.FlexibleScaler(dtype=dtype)
            
            max_epochs = args.epochs
            epoch = 0

            # 记录训练结束时候的 loss 值
            while epoch < max_epochs:
                loss_list = []
                norm_list = []
                for j in range(args.nsamples//args.batch_size):
                    # obtain output of quantization model
                    with traincast():
                        truncate_scale(qlayer, args)
                        # import pdb;pdb.set_trace()
                        if len(position_embeddings_cache) and len(multi_modal_mask_cache):
                            quant_out = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j], multi_modal_mask=multi_modal_mask_cache[j]))
                        elif len(position_embeddings_cache):
                            quant_out = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j]))
                        else:
                            quant_out = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j]))
                        
                        if args.loss_multi_modal: 
                            (audio_mask, image_mask, text_mask) = multi_modal_mask_cache[j]
                            quant_diff = (quant_out-fp_inps[j]).pow(2)
                            text_diff = quant_diff*text_mask
                            vision_diff = quant_diff*image_mask
                            
                            text_loss = text_diff.sum() / text_mask.sum()
                            vision_loss = vision_diff.sum() / image_mask.sum()
                            
                            loss_multi_modal = text_loss + vision_loss
                            if audio_mask is not None:
                                audio_diff = quant_diff*audio_mask
                                audio_loss = audio_diff.sum() / audio_mask.sum()
                                loss_multi_modal = loss_multi_modal + audio_loss
                            loss = loss_multi_modal
                        elif args.loss_multi_modal_mae: 
                            (audio_mask, image_mask, text_mask) = multi_modal_mask_cache[j]
                            quant_diff = (quant_out-fp_inps[j]).abs()
                            text_diff = quant_diff*text_mask
                            vision_diff = quant_diff*image_mask
                            
                            total_mask = text_mask.sum() + image_mask.sum()
                            total_diff = text_diff.sum() + vision_diff.sum()
                            if audio_mask is not None:
                                audio_diff = quant_diff*audio_mask
                                total_mask = total_mask + audio_mask.sum()
                                total_diff = total_diff + audio_diff.sum()
                            loss = total_diff / total_mask
                        elif args.loss_multi_modal_mae_alpha: 
                            (audio_mask, image_mask, text_mask) = multi_modal_mask_cache[j]
                            quant_diff = (quant_out-fp_inps[j]).abs()
                            text_diff = quant_diff*text_mask
                            total_mask = text_mask.sum()
                            total_diff = text_diff.sum()
                            
                            if audio_mask is not None:
                                audio_diff = quant_diff*audio_mask
                                total_mask += audio_mask.sum()
                                audio_grad = get_grad_info_ratio(
                                    grad_info,
                                    f'layers.{i}',
                                    'aud_avg_grad',
                                    getattr(args, 'audio_loss_weight', 1.0),
                                )
                                total_diff += audio_grad * audio_diff.sum()
                                
                            if image_mask is not None:
                                vision_diff = quant_diff*image_mask
                                total_mask += image_mask.sum()
                                vision_grad = get_grad_info_ratio(
                                    grad_info,
                                    f'layers.{i}',
                                    'vis_avg_grad',
                                    getattr(args, 'vision_loss_weight', 1.0),
                                )
                                total_diff += vision_grad * vision_diff.sum()
                            loss = total_diff / total_mask
                        else:
                            loss = loss_func(fp_inps[j].to(torch.float32), quant_out.to(torch.float32))
                        if args.aug_loss:
                            loss += loss_func(fp_inps_2[j], quant_out)
                    if not math.isfinite(loss.item()):
                        logger.info("Loss is NAN, stopping training")
                        import pdb; pdb.set_trace()
                        
                    loss_list.append(loss.detach().cpu())
                    optimizer.zero_grad()
                    norm = loss_scaler(loss, optimizer, parameters= get_mas_parameters(qlayer, use_shift))
                    if norm is not None:
                        norm_list.append(norm.cpu().data)
                    
                    if not check_gradient(qlayer):
                        print("梯度爆炸！训练终止。")
                        import pdb;pdb.set_trace()

                if len(loss_list) > 0:
                    loss_mean = torch.stack(loss_list).mean()
                else:
                    loss_mean = 0
                if len(norm_list) > 0:
                    norm_mean = torch.stack(norm_list).mean()
                else:
                    norm_mean = 0
                logger.info(f"layer {i} iter {epoch} loss:{loss_mean} norm:{norm_mean} max memory_allocated {torch.cuda.max_memory_allocated(lm._device) / 1024**2} ")
                epoch += 1
                if args.auto_epochs and loss_mean.data > 1.0 and max_epochs <= args.epochs:
                    max_epochs += max_epochs
                    logger.info(f"Extending training. New max_epochs: {max_epochs}")
            clear_temp_variable(qlayer)
            del optimizer        
        # real smooth and quantization
        # smooth_and_quant_inplace(qlayer, args, is_llama)
        if args.epochs>0:
            # update input of quantization model
            with torch.no_grad():
                # with torch.cuda.amp.autocast():
                with traincast():
                    for j in range(args.nsamples):
                        if len(position_embeddings_cache) and len(multi_modal_mask_cache):
                            quant_inps[j] = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j], multi_modal_mask=multi_modal_mask_cache[j]))
                        elif len(position_embeddings_cache):
                            quant_inps[j] = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j], position_embeddings=position_embeddings_cache[j]))
                        else:
                            quant_inps[j] = unwrap_layer_output(qlayer(quant_inps[j].unsqueeze(0) if quant_inps[j].dim() == 2 else quant_inps[j], attention_mask=attention_mask_cache[j]))

                    # Apply DeepStack injection between layers (Qwen3-VL only).
                    # In the real model, visual encoder intermediate features are
                    # residually added to hidden states after the first N decoder layers.
                    if visual_pos_masks_cache:
                        for j in range(args.nsamples):
                            fp_inps[j] = apply_deepstack(fp_inps[j], i, j, visual_pos_masks_cache, deepstack_visual_embeds_cache)
                            quant_inps[j] = apply_deepstack(quant_inps[j], i, j, visual_pos_masks_cache, deepstack_visual_embeds_cache)

            register_scales_and_zeros(qlayer)
            layers[i] = qlayer.to("cpu")
            mas_parameters[i] = mas_state_dict(qlayer)
            torch.save(mas_parameters, args.mas_params_output)
        else:
            #  merge_scale的情况下，才需要进行 reuse，这说明是在跑 MAS-Quant 训练出来的模式
            # args.resume 为 False，但是 act_scale 为 True，这说明是在跑 smoothquant 原始的效果
            if os.getenv('inference_mode', 'merged_scales') == 'merged_scales' or (args.resume is None and args.act_scales is not None):
                reuse_scale(qlayer, args)
            register_scales_and_zeros(qlayer)
            layers[i] = qlayer.to("cpu")
        del layer
        torch.cuda.empty_cache()

    del inps
    del quant_inps
    del fp_inps
    del fp_inps_2
    torch.cuda.empty_cache()
    gc.collect()                    
    if 'Qwen2.5-Omni' in args.model:
        model.config.text_config.use_cache = use_cache
    elif 'Qwen3-VL' in args.model:
        model.config.text_config.use_cache = use_cache
        install_qwen3_multimodal_mask_hook(get_qwen_vl_core(model))
    elif is_internvl:
        get_internvl_llm_config(model).use_cache = use_cache
        install_internvl_multimodal_mask_hook(model)
    elif 'MiniCPM' in args.model or 'llama' in args.model:
        model.config.use_cache = use_cache
    return model
