import tqdm
import torch
import torch.nn as nn
from fake_quant import utils
from fake_quant import quant_utils
from fake_quant.gptq.gptq_utils import GPTQ, GPTQConv
import logging

from fake_quant.gptq.internvl_gptq_plus import (
    internvl_visual_clip_rtn,
    gptq_internvl_fwrd_visual_clip_conv1,
    gptq_internvl_fwrd_visual_clip_resblocks,
    internvl_visual_cross_attention_rtn,
    gptq_internvl_fwrd_visual_clip_cross_attention,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class _CatcherSignal(Exception):
    """Internal signal used to stop calibration forward passes after capture."""


def _detach_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, tuple):
        return tuple(_detach_to_cpu(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_to_cpu(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_to_cpu(v) for k, v in obj.items()}
    return obj


def _to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.detach().clone().to(device)
    if isinstance(obj, tuple):
        return tuple(_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _require_samples(count, stage, details=None):
    if count == 0:
        message = (
            f"No InternVL3 calibration samples were collected for {stage}. "
            "Abort quantization instead of producing an invalid checkpoint."
        )
        if details:
            message = f"{message} {details}"
        raise RuntimeError(message)


def internvl3_llm_rtn(model, dev, args, quantizers):
    """RTN quantization for InternVL3/3.5 Qwen-style LLMs."""
    print("-----Rtn Quantization llm---")
    layers = model.language_model.model.layers
    torch.cuda.empty_cache()

    for i in tqdm.tqdm(range(len(layers)), desc="(RtN Quant.) LLM Layers"):
        layer = layers[i]

        subset = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])

        for name in subset:
            if any(p_name in name for p_name in args.skip_names) or "L1" in name:
                continue
            layer_weight_bits = args.llm_w_bits
            quantizer = quant_utils.WeightQuantizer()
            quantizer.configure(
                layer_weight_bits,
                perchannel=True,
                sym=not (args.w_asym),
                mse=args.llm_w_clip,
            )
            W = subset[name].weight.data
            dtype = W.dtype
            quantizer.find_params(W)
            subset[name].weight.data = quantizer.quantize(W).to(dtype)
            quantizers[
                "model.language_model.model.layers.%d.%s" % (i, name)
            ] = quantizer.cpu()
        torch.cuda.empty_cache()


@torch.no_grad()
def gptq_internvl3_fwrd_llm(model, dataset, dev, dataset_name, args, quantizers):
    """GPTQ quantization for InternVL3/3.5 Qwen-style LLMs."""
    print("-----GPTQ Quantization LLM-----")

    llm_config = model.model.config.llm_config
    use_cache = getattr(llm_config, "use_cache", False)
    llm_config.use_cache = False
    language_model = model.model.language_model
    language_use_cache = getattr(language_model.config, "use_cache", None)
    if language_use_cache is not None:
        language_model.config.use_cache = False
    generation_config = getattr(language_model, "generation_config", None)
    generation_use_cache = getattr(generation_config, "use_cache", None)
    if generation_config is not None and generation_use_cache is not None:
        generation_config.use_cache = False

    layers = language_model.model.layers
    print(
        "LLM GPTQ capture target: "
        f"{language_model.model.__class__.__name__}.layers "
        f"(n_layers={len(layers)}, first={layers[0].__class__.__name__})"
    )

    inps = [None] * args.nsamples
    layer_kwargs = [None] * args.nsamples

    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                module = super().__getattr__("module")
                return getattr(module, name)

        def forward(self, inp, **kwargs):
            idx = cache["i"]
            inps[idx] = inp
            layer_kwargs[idx] = _detach_to_cpu(kwargs)
            cache["i"] += 1
            raise _CatcherSignal

    orig_first_layer = layers[0]
    layers[0] = Catcher(orig_first_layer)
    lt = len(dataset.data)
    try:
        for i in tqdm.tqdm(range(lt)):
            if cache["i"] >= args.nsamples:
                break
            if hasattr(model, "use_custom_prompt") and model.use_custom_prompt(
                dataset_name
            ):
                struct = model.build_prompt(dataset.data.iloc[i], dataset=dataset_name)
            else:
                struct = dataset.build_prompt(dataset.data.iloc[i])

            try:
                model.generate(message=struct, dataset=args.dataset_name)
            except _CatcherSignal:
                pass
    finally:
        layers[0] = orig_first_layer

    actual_nsamples = cache["i"]
    print(f"Collected {actual_nsamples}/{args.nsamples} LLM decoder calibration samples.")
    _require_samples(
        actual_nsamples,
        "LLM decoder",
        details=f"Capture target was {layers[0].__class__.__name__}.",
    )

    outs = [None] * actual_nsamples

    sequential = [
        [
            "self_attn.q_proj.module",
            "self_attn.k_proj.module",
            "self_attn.v_proj.module",
        ],
        ["self_attn.o_proj.module"],
        ["mlp.gate_proj.module", "mlp.up_proj.module"],
    ]
    if args.llm_split:
        sequential.append(["mlp.down_proj.L2"])
    else:
        sequential.append(["mlp.down_proj.module"])

    def _replay_layer(layer, j):
        layer_device = next(layer.parameters()).device
        hidden_states = inps[j].detach().clone().to(layer_device)
        kwargs = _to_device(layer_kwargs[j], layer_device)
        kwargs = dict(kwargs) if kwargs is not None else {}
        kwargs["past_key_values"] = None
        kwargs.pop("past_key_value", None)
        kwargs["use_cache"] = False
        out = layer(hidden_states, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    for i in range(len(layers)):
        print(f"\nLayer {i}:", flush=True, end=" ")
        layer = layers[i]
        full = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])
        for names in sequential:
            if any(any(p_name in n for p_name in args.skip_names) for n in names):
                continue
            subset = {n: full[n] for n in names}

            gptq = {}
            for name in subset:
                print(f"{name}", end="  ", flush=True)
                layer_weight_bits = args.llm_w_bits
                layer_weight_sym = not (args.w_asym)
                gptq[name] = GPTQ(subset[name])
                gptq[name].quantizer = quant_utils.WeightQuantizer()
                gptq[name].quantizer.configure(
                    layer_weight_bits,
                    perchannel=True,
                    sym=layer_weight_sym,
                    mse=args.llm_w_clip,
                )

            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(inp[0].data, out.data)

                return tmp

            handles = []
            for name in subset:
                handles.append(subset[name].register_forward_hook(add_batch(name)))
            for j in range(actual_nsamples):
                outs[j] = _replay_layer(layer, j)
            for h in handles:
                h.remove()

            for name in subset:
                layer_w_groupsize = args.w_groupsize
                gptq[name].fasterquant(
                    percdamp=args.percdamp,
                    groupsize=layer_w_groupsize,
                    actorder=args.act_order,
                    static_groups=False,
                )
                quantizers[
                    "model.language_model.model.layers.%d.%s" % (i, name)
                ] = gptq[name].quantizer
                gptq[name].free()

        for j in range(actual_nsamples):
            outs[j] = _replay_layer(layer, j)

        layers[i] = layer
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    llm_config.use_cache = use_cache
    if language_use_cache is not None:
        language_model.config.use_cache = language_use_cache
    if generation_config is not None and generation_use_cache is not None:
        generation_config.use_cache = generation_use_cache
    utils.cleanup_memory(verbos=True)
    print("\n-----GPTQ Quantization LLM Done-----")
    return quantizers


@torch.no_grad()
def internvl3_rtn_gptq_fwrd_plus(model, dataset, dev, dataset_name, args):
    logging.info("-----RTN Or GPTQ Quantization-----")

    quantizers = dict()

    if args.quant_visual_clip:
        if args.visual_w_rtn:
            internvl_visual_clip_rtn(model.model, dev, args)
        else:
            gptq_internvl_fwrd_visual_clip_conv1(
                model, dataset, dev, dataset_name, args, quantizers
            )
            gptq_internvl_fwrd_visual_clip_resblocks(
                model, dataset, dev, dataset_name, args, quantizers
            )

    if args.quant_cross_attention:
        if args.visual_w_rtn:
            internvl_visual_cross_attention_rtn(model.model, dev, args)
        else:
            gptq_internvl_fwrd_visual_clip_cross_attention(
                model, dataset, dev, dataset_name, args, quantizers
            )

    if args.quant_llm:
        if args.llm_w_rtn:
            internvl3_llm_rtn(model.model, dev, args, quantizers)
        else:
            gptq_internvl3_fwrd_llm(
                model, dataset, dev, dataset_name, args, quantizers
            )
    return quantizers
