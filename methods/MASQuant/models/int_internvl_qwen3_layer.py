# coding=utf-8

import torch
from torch import nn
from typing import Optional, Tuple

from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul
from quantize.omni_norm import OmniLlamaRMSNorm

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import repeat_kv
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def _move_multi_modal_mask(multi_modal_mask, device):
    if multi_modal_mask is None:
        return None
    return tuple(mask.to(device) if mask is not None and mask.device != device else mask for mask in multi_modal_mask)


class QuantInternVLQwen3MLP(nn.Module):
    def __init__(self, org_module: nn.Module, config, args=None, layer_idx=0):
        super().__init__()
        support_training = args.mode == "train"
        self.gate_proj = QuantLinear(
            org_module.gate_proj,
            args.weight_quant_params,
            args.act_quant_params,
            support_training=support_training,
            name=f"gate_proj_{layer_idx}",
            layer_index=layer_idx,
            mode=args.mode,
        )
        self.down_proj = QuantLinear(
            org_module.down_proj,
            args.weight_quant_params,
            args.act_quant_params,
            name=f"down_proj_{layer_idx}",
            layer_index=layer_idx,
            mode=args.mode,
        )
        self.up_proj = QuantLinear(
            org_module.up_proj,
            args.weight_quant_params,
            args.act_quant_params,
            support_training=support_training,
            name=f"up_proj_{layer_idx}",
            layer_index=layer_idx,
            mode=args.mode,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x, multi_modal_mask=None):
        gate = self.gate_proj(x, multi_modal_mask)
        up = self.up_proj(x, multi_modal_mask)
        return self.down_proj(self.act_fn(gate) * up)


class QuantInternVLQwen3Attention(nn.Module):
    def __init__(self, org_module: nn.Module, config, args=None, layer_idx=0):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        support_training = args.mode == "train"
        self.q_proj = QuantLinear(
            org_module.q_proj,
            args.weight_quant_params,
            args.act_quant_params,
            support_training=support_training,
            name=f"q_proj_{layer_idx}",
            layer_index=layer_idx,
            mode=args.mode,
        )
        self.k_proj = QuantLinear(
            org_module.k_proj,
            args.weight_quant_params,
            args.act_quant_params,
            support_training=support_training,
            name=f"k_proj_{layer_idx}",
            layer_index=layer_idx,
            mode=args.mode,
        )
        self.v_proj = QuantLinear(
            org_module.v_proj,
            args.weight_quant_params,
            args.act_quant_params,
            support_training=support_training,
            name=f"v_proj_{layer_idx}",
            layer_index=layer_idx,
            mode=args.mode,
        )
        self.o_proj = QuantLinear(
            org_module.o_proj,
            args.weight_quant_params,
            args.act_quant_params,
            support_training=support_training,
            name=f"o_proj_{layer_idx}",
            layer_index=layer_idx,
            mode=args.mode,
        )

        q_norm_eps = getattr(org_module.q_norm, "variance_epsilon", getattr(config, "rms_norm_eps", 1e-6))
        k_norm_eps = getattr(org_module.k_norm, "variance_epsilon", getattr(config, "rms_norm_eps", 1e-6))
        self.q_norm = OmniLlamaRMSNorm(org_module.q_norm, eps=q_norm_eps)
        self.k_norm = OmniLlamaRMSNorm(org_module.k_norm, eps=k_norm_eps)

        self.qkt_matmul = QuantMatMul(args.q_quant_params, args.k_quant_params, matmul_func=torch.matmul)
        self.pv_matmul = QuantMatMul(args.p_quant_params, args.v_quant_params, matmul_func=torch.matmul)
        self.use_weight_quant = False
        self.use_act_quant = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        multi_modal_mask=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states, multi_modal_mask).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states, multi_modal_mask).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states, multi_modal_mask).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        if query_states.device.type == "cuda" and causal_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        q_len = hidden_states.shape[-2]
        is_causal = True if causal_mask is None and q_len > 1 else False
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1)
        attn_output = self.o_proj(attn_output, multi_modal_mask)
        return attn_output, None

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        for module in self.modules():
            if isinstance(module, (QuantLinear, QuantMatMul)):
                module.set_quant_state(weight_quant, act_quant)


class QuantInternVLQwen3DecoderLayer(nn.Module):
    def __init__(self, config, ori_layer, args, layer_idx=0):
        super().__init__()
        self.hidden_size = config.hidden_size
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None and layer_idx < len(layer_types):
            default_attention_type = layer_types[layer_idx]
        else:
            default_attention_type = "full_attention"
        self.attention_type = getattr(ori_layer, "attention_type", default_attention_type)
        self.self_attn = QuantInternVLQwen3Attention(
            org_module=ori_layer.self_attn,
            config=config,
            args=args,
            layer_idx=layer_idx,
        )
        self.mlp = QuantInternVLQwen3MLP(
            org_module=ori_layer.mlp,
            config=config,
            args=args,
            layer_idx=layer_idx,
        )
        self.input_layernorm = OmniLlamaRMSNorm(
            ori_layer.input_layernorm,
            eps=ori_layer.input_layernorm.variance_epsilon,
        )
        self.post_attention_layernorm = OmniLlamaRMSNorm(
            ori_layer.post_attention_layernorm,
            eps=ori_layer.post_attention_layernorm.variance_epsilon,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        multi_modal_mask=None,
        **kwargs,
    ) -> torch.Tensor:
        if multi_modal_mask is None:
            multi_modal_mask = getattr(self, "_mas_multi_modal_mask", None)
        multi_modal_mask = _move_multi_modal_mask(multi_modal_mask, hidden_states.device)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            multi_modal_mask=multi_modal_mask,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, multi_modal_mask)
        hidden_states = residual + hidden_states
        return hidden_states

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        for module in self.modules():
            if isinstance(module, (QuantLinear, QuantMatMul)):
                module.set_quant_state(weight_quant, act_quant)
