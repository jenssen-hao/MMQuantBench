import gc
import os
import copy
import torch
import functools
import torch.nn as nn

from transformers.models.bloom.modeling_bloom import BloomBlock, BloomGelu
from transformers.models.opt.modeling_opt import OPTDecoderLayer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.activations import GELUActivation

from collections import defaultdict
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from .qmodule import ScaledActivation
from .quantizer import get_module_by_name_suffix
from qmllm.utils.search import get_op_by_name, get_op_name, set_op_by_name
from qmllm.quantization.quant_funcs import pseudo_quantize_tensor
from qmllm.quantization.qlinear import WALinear

__all__ = ["auto_scale_block_wa_distort"]


@torch.no_grad()
def get_weight_scale(weight, q_group_size=-1):
    org_shape = weight.shape
    if q_group_size > 0:
        weight = weight.view(-1, q_group_size)
    scale = weight.abs() / weight.abs().amax(dim=1, keepdim=True)
    scale = scale.view(org_shape)
    scale = scale.mean(0)
    return scale


@torch.no_grad()
def get_act_scale(x):
    return x.abs().view(-1, x.shape[-1]).mean(0)


def _reshape_scales_for(scales, x):
    return scales.view(*([1] * (x.dim() - 1)), -1)


def _iter_batch_slices(batch_size, micro_batch):
    for start in range(0, batch_size, micro_batch):
        yield start, min(start + micro_batch, batch_size)


def _is_cuda_oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower()
    )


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
def scale_ln_fcs(ln, fcs, scales):
    if not isinstance(fcs, list):
        fcs = [fcs]

    scales = scales.to(ln.weight.device)

    ln.weight.div_(scales)
    if hasattr(ln, "bias") and ln.bias is not None:
        ln.bias.div_(scales)

    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))

    for p in ln.parameters():
        assert torch.isnan(p).sum() == 0
    for fc in fcs:
        for p in fc.parameters():
            assert torch.isnan(p).sum() == 0


@torch.no_grad()
def scale_fc_fc(fc1, fc2, scales):
    assert isinstance(fc1, nn.Linear)
    assert isinstance(fc2, nn.Linear)
    # assert fc1.out_features == fc2.in_features

    scales = scales.to(fc1.weight.device)

    # fc1.weight.div_(scales.view(-1, 1))
    fc1.weight[-scales.size(0) :].div_(scales.view(-1, 1))
    if fc1.bias is not None:
        fc1.bias.div_(scales.view(-1))

    fc2.weight.mul_(scales.view(1, -1))

    for p in fc1.parameters():
        assert torch.isnan(p).sum() == 0
    for p in fc2.parameters():
        assert torch.isnan(p).sum() == 0


@torch.no_grad()
def scale_gelu_fc(gelu, fc, scales):
    assert isinstance(gelu, (nn.GELU, BloomGelu, GELUActivation))
    assert isinstance(fc, nn.Linear)

    fc.weight.mul_(scales.view(1, -1).to(fc.weight.device))

    for p in fc.parameters():
        assert torch.isnan(p).sum() == 0


@torch.no_grad()
def auto_scale_block_wa_distort(module, module_kwargs, w_bit, a_bit, q_config, input_feat, ans_mask, vis_mask, reweight_ratio_dict, q_input, loss_mode="mae"):

    if "use_cache" in module_kwargs:
        module_kwargs.pop("use_cache")

    def _cache_block_outputs(block, x, kwargs, micro_batch, device):
        batch_size = x.shape[0]
        while True:
            outputs = []
            try:
                for start, end in _iter_batch_slices(batch_size, micro_batch):
                    batch_x = x[start:end].to(device)
                    batch_kwargs = _slice_kwargs(kwargs, start, end, batch_size, device)
                    out = block(batch_x, **batch_kwargs)
                    if isinstance(out, tuple):
                        out = out[0]
                    outputs.append(out.detach().cpu())
                    del batch_x, batch_kwargs, out
                org_out = torch.cat(outputs, dim=0)
                outputs.clear()
                return org_out, micro_batch
            except Exception as error:
                outputs.clear()
                if not _is_cuda_oom(error) or micro_batch <= 1:
                    raise
                del error
                gc.collect()
                torch.cuda.empty_cache()
                micro_batch = max(1, micro_batch // 2)

    def _compute_search_loss(block, new_block, org_out, x_q, scales, kwargs, micro_batch, device, reweight_ratio):
        total_loss = 0.0
        total_den = 0.0
        total_ans_loss = 0.0
        total_ans_den = 0.0
        total_vis_loss = 0.0
        total_vis_den = 0.0
        batch_size = x_q.shape[0]

        for start, end in _iter_batch_slices(batch_size, micro_batch):
            batch_x_q = x_q[start:end].to(device)
            batch_org_out = org_out[start:end].to(device)
            batch_kwargs = _slice_kwargs(kwargs, start, end, batch_size, device)

            x_scale = batch_x_q / _reshape_scales_for(scales, batch_x_q)
            if isinstance(block, nn.Linear):
                out = new_block(x_scale, **batch_kwargs)
            else:
                out = block(x_scale, **batch_kwargs)
            if isinstance(out, tuple):
                out = out[0]

            diff = (batch_org_out - out).float()
            diff = diff.pow(2) if loss_mode == "mse" else diff.abs()

            if ans_mask is not None and vis_mask is not None and reweight_ratio is not None:
                batch_ans_mask = ans_mask[start:end].to(device)
                batch_vis_mask = vis_mask[start:end].to(device)
                ans_mask_expand = batch_ans_mask.unsqueeze(-1).expand_as(out)
                vis_mask_expand = batch_vis_mask.unsqueeze(-1).expand_as(out)
                ans_den = ans_mask_expand.sum().item()
                vis_den = vis_mask_expand.sum().item()

                if ans_den > 0:
                    total_ans_loss += (diff * ans_mask_expand).sum().item()
                    total_ans_den += ans_den
                if vis_den > 0:
                    total_vis_loss += (diff * vis_mask_expand).sum().item()
                    total_vis_den += vis_den
            elif ans_mask is not None and vis_mask is None:
                batch_ans_mask = ans_mask[start:end].to(device)
                ans_mask_expand = batch_ans_mask.unsqueeze(-1).expand_as(out)
                ans_den = ans_mask_expand.sum().item()
                if ans_den > 0:
                    total_loss += (diff * ans_mask_expand).sum().item()
                    total_den += ans_den
            else:
                total_loss += diff.sum().item()
                total_den += diff.numel()

            del batch_x_q, batch_org_out, batch_kwargs, x_scale, out, diff

        if ans_mask is not None and vis_mask is not None and reweight_ratio is not None:
            if loss_mode == "mse":
                if total_ans_den == 0 or total_vis_den == 0:
                    return float("inf")
                return (total_ans_loss / total_ans_den) + reweight_ratio * (total_vis_loss / total_vis_den)
            den = total_ans_den + total_vis_den
            if den == 0:
                return float("inf")
            return (total_ans_loss + reweight_ratio * total_vis_loss) / den

        if total_den == 0:
            return float("inf")
        return total_loss / total_den

    def _search_module_scale_wa_distort(block, linears2scale: list, layers_name, x, x_q, reweight_ratio, kwargs={}):
        # w: co, ci
        # x: n, ci
        device = next(block.parameters()).device
        x_max = get_act_scale(x_q)
        micro_batch, mb_source, mb_info = _auto_micro_batch_size(x_q, device)
        _log_micro_batch(f"scale-search {block.__class__.__name__}", micro_batch, x_q.shape[0], mb_source, mb_info)
        org_out, micro_batch = _cache_block_outputs(block, x, kwargs, micro_batch, device)

        best_error = float("inf")
        best_ratio = -1
        best_scales = None

        n_grid = 20
        history = []

        org_sd = {k: v.cpu() for k, v in block.state_dict().items()}
        for ratio_idx in range(n_grid):
            ratio = ratio_idx * 1 / n_grid
            scales = x_max.pow(ratio).clamp(min=1e-4).view(-1)
            scales = scales / (scales.max() * scales.min()).sqrt()
            scales = scales.to(device)

            if isinstance(block, nn.Linear):
                new_block = None
            for fc, fc_name in zip(linears2scale, layers_name):
                # fc.weight.mul_(scales.view(1, -1).to(fc.weight.device))
                # fc.weight.data = w_quantize_func(fc.weight.data) / (scales.view(1, -1))
                fc.weight.mul_(scales.view(1, -1).to(fc.weight.device))
                new_fc = WALinear.from_float(fc, weight_quant="per_channel", act_quant="per_token", w_bit=w_bit, a_bit=a_bit)
                
                if isinstance(block, nn.Linear):
                    new_block = copy.deepcopy(new_fc)                   
                else:
                    setattr(block, fc_name, new_fc)
                    
                del new_fc
                torch.cuda.empty_cache()

            while True:
                try:
                    loss = _compute_search_loss(
                        block=block,
                        new_block=new_block if isinstance(block, nn.Linear) else None,
                        org_out=org_out,
                        x_q=x_q,
                        scales=scales,
                        kwargs=kwargs,
                        micro_batch=micro_batch,
                        device=device,
                        reweight_ratio=reweight_ratio,
                    )
                    break
                except Exception as error:
                    if not _is_cuda_oom(error) or micro_batch <= 1:
                        raise
                    del error
                    gc.collect()
                    torch.cuda.empty_cache()
                    micro_batch = max(1, micro_batch // 2)
                    print(f"[MBQ micro-batch] scale-search OOM retry: {micro_batch}/{x_q.shape[0]}")

            if isinstance(loss, torch.Tensor):
                loss = loss.item()

            history.append(loss)
            is_best = loss < best_error
            if is_best:
                best_error = loss
                best_ratio = ratio
                best_scales = scales.detach().cpu()

            # restore the block
            for fc, fc_name in zip(linears2scale, layers_name):
                if isinstance(block, nn.Linear):
                    continue
                else:
                    setattr(block, fc_name, fc)
            
            if isinstance(block, nn.Linear):
                del new_block 
            torch.cuda.empty_cache()
            block.load_state_dict(org_sd)
        if best_ratio == -1:
            print(history)
            raise Exception
        # print(best_ratio)
        best_scales = best_scales.view(-1)

        assert torch.isnan(best_scales).sum() == 0, best_scales
        return best_scales.detach()

    def _auto_get_scale_wa_distort(prev_op, layers, layers_name, inp, inp_q, reweight_ratio, module2inspect=None, kwargs={}):
        # module2inspect: if given, we will check the output diff of this module instead of layers
        if module2inspect is None:
            assert len(layers) == 1
            module2inspect = layers[0]

        scales = _search_module_scale_wa_distort(module2inspect, layers, layers_name, inp, inp_q, reweight_ratio, kwargs)
        scales = scales.detach().cpu()
        # prev_op_name, [layer_name], scale
        return (
            get_op_name(module, prev_op),
            tuple([get_op_name(module, m) for m in layers]),
            scales,
        )

    scales_list = []  # return the searched scales


    def _auto_get_input_feat_distort(inps_q, scales_list=None):

        # org_sd = {k: v.cpu() for k, v in module.state_dict().items()}

        new_module = copy.deepcopy(module)

        named_linears = {name: m for name, m in new_module.named_modules() if isinstance(m, nn.Linear)}

        if scales_list is not None:
            apply_scale(new_module, scales_list)
            new_module.cuda()
            for n, m in named_linears.items():
                new_linear = WALinear.from_float(m, weight_quant="per_channel", act_quant="per_token", w_bit=w_bit, a_bit=a_bit)
                father_module = get_module_by_name_suffix(new_module, '.'.join(n.split(".")[:-1]))
                setattr(father_module, n.split('.')[-1], new_linear)
                del new_linear, m
                torch.cuda.empty_cache()

            named_linears = {name: m for name, m in new_module.named_modules() if isinstance(m, WALinear)}  
        

        def cache_input_hook(m, x, y, name, feat_dict):
            x = x[0]
            x = x.detach().cpu()
            feat_dict[name].append(x)

        input_feat_q = defaultdict(list)
        handles = []
        for name in named_linears:
            handles.append(
                named_linears[name].register_forward_hook(
                    functools.partial(cache_input_hook, name=name, feat_dict=input_feat_q)
                )
            )

        device = next(new_module.parameters()).device
        micro_batch, mb_source, mb_info = _auto_micro_batch_size(inps_q, device, memory_multiplier=18)
        _log_micro_batch(
            f"distort-input-features {module.__class__.__name__}",
            micro_batch,
            inps_q.shape[0],
            mb_source,
            mb_info,
        )
        batch_size = inps_q.shape[0]
        while True:
            try:
                for start, end in _iter_batch_slices(batch_size, micro_batch):
                    batch_inps_q = inps_q[start:end].to(device)
                    batch_kwargs = _slice_kwargs(module_kwargs, start, end, batch_size, device)
                    new_module(batch_inps_q, **batch_kwargs)
                    del batch_inps_q, batch_kwargs
                break
            except Exception as error:
                if not _is_cuda_oom(error) or micro_batch <= 1:
                    raise
                del error
                gc.collect()
                torch.cuda.empty_cache()
                for values in input_feat_q.values():
                    values.clear()
                micro_batch = max(1, micro_batch // 2)
                print(f"[MBQ micro-batch] distort-input-features OOM retry: {micro_batch}/{batch_size}")
        for h in handles:
            h.remove()
    
        input_feat_q = {k: torch.cat(v, dim=0) for k, v in input_feat_q.items()}

        del new_module
        torch.cuda.empty_cache()

        # module.load_state_dict(org_sd)

        return input_feat_q


    if isinstance(module, OPTDecoderLayer):
        # attention input
        scales_list.append(
            _auto_get_scale(
                prev_op=module.self_attn_layer_norm,
                layers=[
                    module.self_attn.q_proj,
                    module.self_attn.k_proj,
                    module.self_attn.v_proj,
                ],
                inp=input_feat["self_attn.q_proj"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )
        # attn out
        scales_list.append(
            _auto_get_scale(
                prev_op=module.self_attn.v_proj,
                layers=[module.self_attn.out_proj],
                inp=input_feat["self_attn.out_proj"],
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.final_layer_norm,
                layers=[module.fc1],
                inp=input_feat["fc1"],
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.fc1,
                layers=[module.fc2],
                inp=input_feat["fc2"],
            )
        )

    elif isinstance(module, LlamaDecoderLayer):
        # attention input
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.input_layernorm,
                layers=[
                    module.self_attn.q_proj,
                    module.self_attn.k_proj,
                    module.self_attn.v_proj,
                ],
                layers_name=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                ],
                inp=input_feat["self_attn.q_proj"],
                inp_q=input_feat_q["self_attn.q_proj"],
                reweight_ratio=reweight_ratio_dict["attn"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )
        # attn out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            scales_list.append(
                _auto_get_scale_wa_distort(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    layers_name=["o_proj"],
                    inp=input_feat["self_attn.o_proj"],
                    inp_q=input_feat_q["self_attn.o_proj"],
                    reweight_ratio=reweight_ratio_dict["attn"],
                )
            )
        # fc1
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                layers_name=["gate_proj", "up_proj"],
                inp=input_feat["mlp.gate_proj"],
                inp_q=input_feat_q["mlp.gate_proj"],
                reweight_ratio=reweight_ratio_dict["mlp"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                layers_name=["down_proj"],
                inp=input_feat["mlp.down_proj"],
                inp_q=input_feat_q["mlp.down_proj"],
                reweight_ratio=reweight_ratio_dict["mlp"],
            )
        )

    elif isinstance(module, BloomBlock):
        # attention input
        scales_list.append(
            _auto_get_scale(
                prev_op=module.input_layernorm,
                layers=[module.self_attention.query_key_value],
                inp=input_feat["self_attention.query_key_value"],
                module2inspect=module,
                kwargs=module_kwargs,
            )
        )
        # attn out
        # Please refer to https://github.com/mit-han-lab/llm-awq/issues/2#issuecomment-1606297469
        """
        scales_list.append(_auto_get_scale(
            prev_op=module.self_attention.query_key_value,
            layers=[module.self_attention.dense],
            inp=input_feat['self_attention.dense'],
        ))
        """
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.dense_h_to_4h],
                inp=input_feat["mlp.dense_h_to_4h"],
                module2inspect=module,
                kwargs=module_kwargs,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.gelu_impl,
                layers=[module.mlp.dense_4h_to_h],
                inp=input_feat["mlp.dense_4h_to_h"],
            )
        )
    elif "mpt" in str(module.__class__).lower():
        # attention input
        scales_list.append(
            _auto_get_scale(
                prev_op=module.norm_1,
                layers=[module.attn.Wqkv],
                inp=input_feat["attn.Wqkv"],
                module2inspect=module.attn,
                kwargs=module_kwargs,
            )
        )

        # attn out
        scales_list.append(
            _auto_get_scale(
                prev_op=module.attn.Wqkv,
                layers=[module.attn.out_proj],
                inp=input_feat["attn.out_proj"],
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.norm_2,
                layers=[module.ffn.up_proj],
                inp=input_feat["ffn.up_proj"],
                module2inspect=module.ffn,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.ffn.act,
                layers=[module.ffn.down_proj],
                inp=input_feat["ffn.down_proj"],
            )
        )

    elif "falcon" in str(module.__class__).lower():
        # attn out
        # Haotian: TBD: need to handle repeated scales for MQ
        """
        scales_list.append(_auto_get_scale(
            prev_op=module.self_attention.query_key_value,
            layers=[module.self_attention.dense],
            inp=input_feat['self_attention.dense'],
        ))
        """
        # fc1, as long as it is scaled, everything is screwed up
        if "falcon-7b" in str(module.__class__).lower():
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.input_layernorm,
                    layers=[
                        module.mlp.dense_h_to_4h,
                        module.self_attention.query_key_value,
                    ],
                    inp=input_feat["self_attention.query_key_value"],
                    module2inspect=module,
                    kwargs=module_kwargs,
                )
            )
        elif "falcon-40b" in str(module.__class__).lower():
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.ln_attn,
                    layers=[module.self_attention.query_key_value],
                    inp=input_feat["self_attention.query_key_value"],
                    module2inspect=module,
                    kwargs=module_kwargs,
                )
            )
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.ln_mlp,
                    layers=[module.mlp.dense_h_to_4h],
                    inp=input_feat["mlp.dense_h_to_4h"],
                    module2inspect=module,
                    kwargs=module_kwargs,
                )
            )
        else:
            raise NotImplementedError(
                "Unknown Falcon architecture, currently only falcon-7b and falcon-40b are supported"
            )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.act,
                layers=[module.mlp.dense_4h_to_h],
                inp=input_feat["mlp.dense_4h_to_h"],
            )
        )
    elif "bigcode" in str(module.__class__).lower():
        scales_list.append(
            _auto_get_scale(
                prev_op=module.ln_1,
                layers=[module.attn.c_attn],
                inp=input_feat["attn.c_attn"],
                module2inspect=module.attn,
                kwargs=module_kwargs,
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.ln_2,
                layers=[module.mlp.c_fc],
                inp=input_feat["mlp.c_fc"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.act,
                layers=[module.mlp.c_proj],
                inp=input_feat["mlp.c_proj"],
            )
        )
    elif "neox" in str(module.__class__).lower():
        scales_list.append(
            _auto_get_scale(
                prev_op=module.input_layernorm,
                layers=[module.attention.query_key_value],
                inp=input_feat["attention.query_key_value"],
                module2inspect=module.attention,
                kwargs=module_kwargs,
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.dense_h_to_4h],
                inp=input_feat["mlp.dense_h_to_4h"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.act,
                layers=[module.mlp.dense_4h_to_h],
                inp=input_feat["mlp.dense_4h_to_h"],
            )
        )
    elif module.__class__.__name__ in ("Qwen2DecoderLayer", "Qwen3DecoderLayer", "Qwen3VLTextDecoderLayer"):
        # attention input
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.input_layernorm,
                layers=[
                    module.self_attn.q_proj,
                    module.self_attn.k_proj,
                    module.self_attn.v_proj,
                ],
                layers_name=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                ],
                inp=input_feat["self_attn.q_proj"],
                inp_q=input_feat_q["self_attn.q_proj"],
                reweight_ratio=reweight_ratio_dict["attn"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )
        # attn out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            scales_list.append(
                _auto_get_scale_wa_distort(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    layers_name=["o_proj"],
                    inp=input_feat["self_attn.o_proj"],
                    inp_q=input_feat_q["self_attn.o_proj"],
                    reweight_ratio=reweight_ratio_dict["attn"],
                )
            )
        # fc1
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                layers_name=["gate_proj", "up_proj"],
                inp=input_feat["mlp.gate_proj"],
                inp_q=input_feat_q["mlp.gate_proj"],
                reweight_ratio=reweight_ratio_dict["mlp"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                layers_name=["down_proj"],
                inp=input_feat["mlp.down_proj"],
                inp_q=input_feat_q["mlp.down_proj"],
                reweight_ratio=reweight_ratio_dict["mlp"],
            )
        )
    elif module.__class__.__name__ == "InternLM2DecoderLayer":
        # attention input
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.attention_norm,
                layers=[
                    module.attention.wqkv,
                ],
                layers_name=[
                    "wqkv",
                ],
                inp=input_feat["attention.wqkv"],
                inp_q=input_feat_q["attention.wqkv"],
                reweight_ratio=reweight_ratio_dict["attn"],
                module2inspect=module.attention,
                kwargs=module_kwargs,
            )
        )
        # attn out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        if module.attention.wqkv.weight.shape == module.attention.wo.weight.shape:
            scales_list.append(
                _auto_get_scale_wa_distort(
                    prev_op=module.attention.wqkv,
                    layers=[module.attention.wo],
                    layers_name=["wo"],
                    inp=input_feat["attention.wo"],
                    inp_q=input_feat_q["attention.wo"],
                    reweight_ratio=reweight_ratio_dict["attn"],
                )
            )
        # fc1
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.ffn_norm,
                layers=[module.feed_forward.w1, module.feed_forward.w3],
                layers_name=["w1","w3"],
                inp=input_feat["feed_forward.w1"],
                inp_q=input_feat_q["feed_forward.w1"],
                reweight_ratio=reweight_ratio_dict["mlp"],
                module2inspect=module.feed_forward,
            )
        )
        # fc2
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.feed_forward.w3,
                layers=[module.feed_forward.w2],
                layers_name=["w2"],
                inp=input_feat["feed_forward.w2"],
                inp_q=input_feat_q["feed_forward.w2"],
                reweight_ratio=reweight_ratio_dict["mlp"],
            )
        )
    elif module.__class__.__name__ == "Qwen2VLDecoderLayer":
        # attention input
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.input_layernorm,
                layers=[
                    module.self_attn.q_proj,
                    module.self_attn.k_proj,
                    module.self_attn.v_proj,
                ],
                layers_name=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                ],
                inp=input_feat["self_attn.q_proj"],
                inp_q=input_feat_q["self_attn.q_proj"],
                reweight_ratio=reweight_ratio_dict["attn"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )
        # attn out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            scales_list.append(
                _auto_get_scale_wa_distort(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    layers_name=["o_proj"],
                    inp=input_feat["self_attn.o_proj"],
                    inp_q=input_feat_q["self_attn.o_proj"],
                    reweight_ratio=reweight_ratio_dict["attn"],
                )
            )
        # fc1
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                layers_name=["gate_proj", "up_proj"],
                inp=input_feat["mlp.gate_proj"],
                inp_q=input_feat_q["mlp.gate_proj"],
                reweight_ratio=reweight_ratio_dict["mlp"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        input_feat_q = _auto_get_input_feat_distort(
            inps_q=q_input,
            scales_list=scales_list,
        )
        scales_list.append(
            _auto_get_scale_wa_distort(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                layers_name=["down_proj"],
                inp=input_feat["mlp.down_proj"],
                inp_q=input_feat_q["mlp.down_proj"],
                reweight_ratio=reweight_ratio_dict["mlp"],
            )
        )
    else:
        raise NotImplementedError(f"{type(module)} not supported yet!")

    return scales_list

def apply_scale(module, scales_list, input_feat_dict=None):
    for prev_op_name, layer_names, scales in scales_list:
        prev_op = get_op_by_name(module, prev_op_name)
        layers = [get_op_by_name(module, name) for name in layer_names]

        prev_op.cuda()
        for layer in layers:
            layer.cuda()
        scales.cuda()

        if isinstance(prev_op, nn.Linear):
            assert len(layers) == 1
            scale_fc_fc(prev_op, layers[0], scales)
        elif (isinstance(prev_op, (nn.LayerNorm, LlamaRMSNorm)) or prev_op.__class__.__name__ in ("InternLM2RMSNorm", "Qwen2RMSNorm", "Qwen3RMSNorm", "Qwen3VLTextRMSNorm")):
            scale_ln_fcs(prev_op, layers, scales)
        elif isinstance(prev_op, (nn.GELU, BloomGelu, GELUActivation)):
            new_module = ScaledActivation(prev_op, scales)
            set_op_by_name(module, prev_op_name, new_module)
            scale_gelu_fc(prev_op, layers[0], scales)
        else:
            raise NotImplementedError(f"prev_op {type(prev_op)} not supported yet!")

        # apply the scaling to input feat if given;
        if input_feat_dict is not None:
            for layer_name in layer_names:
                inp = input_feat_dict[layer_name]
                inp.div_(scales.view(1, -1).to(inp.device))

        prev_op.cpu()
        for layer in layers:
            layer.cpu()
        scales.cpu()
