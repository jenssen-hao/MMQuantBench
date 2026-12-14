import math
import time
import tqdm
import torch
import torch.nn as nn
from fake_quant import utils
from fake_quant import quant_utils
from fake_quant.gptq.gptq_utils import GPTQ, GPTQConv
import logging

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
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _get_qwen3_text_model(qwen3_model):
    base_model = qwen3_model.model
    if hasattr(base_model, "language_model"):
        return base_model.language_model
    return base_model.model


def _require_samples(count, stage, details=None):
    if count == 0:
        message = (
            f"No Qwen3-VL calibration samples were collected for {stage}. "
            "Abort quantization instead of producing an invalid checkpoint."
        )
        if details:
            message = f"{message} {details}"
        raise RuntimeError(message)


def qwen3vl_visual_clip_rtn(model, dev, args, quantizers):
    quantizer = quant_utils.WeightQuantizer()
    quantizer.configure(
        args.visual_w_bits,
        perchannel=True,
        sym=not (args.w_asym),
        mse=args.visual_w_clip,
    )
    W = model.visual.patch_embed.proj.module.weight.data
    quantizer.find_params(W)
    model.visual.patch_embed.proj.module.weight.data = quantizer.quantize(W).to(
        model.visual.patch_embed.proj.module.weight.dtype
    )
    quantizers["model.visual.patch_embed.proj.module"] = quantizer.cpu()

    layers = model.visual.blocks
    for i in tqdm.tqdm(
        range(len(layers)), desc="(RtN Quant.) visual transformer Layers"
    ):
        layer = layers[i]

        subset = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])

        for name in subset:
            if any(p_name in name for p_name in args.skip_names) or "L1" in name:
                continue
            layer_weight_bits = args.visual_w_bits
            quantizer = quant_utils.WeightQuantizer()
            quantizer.configure(
                layer_weight_bits,
                perchannel=True,
                sym=not (args.w_asym),
                mse=args.visual_w_clip,
            )
            W = subset[name].weight.data
            dtype = W.dtype
            quantizer.find_params(W)
            subset[name].weight.data = quantizer.quantize(W).to(dtype)
            quantizers["model.visual.blocks.%d.%s" % (i, name)] = quantizer.cpu()
        torch.cuda.empty_cache()


@torch.no_grad()
def gptq_qwen3vl_fwrd_visual_clip_conv1(
    model, dataset, dev, dataset_name, args, quantizers
):
    vision_model = model.model.visual
    inps = [None] * args.nsamples
    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            raise _CatcherSignal

    orig_patch_embed = vision_model.patch_embed
    vision_model.patch_embed = Catcher(orig_patch_embed)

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
        vision_model.patch_embed = orig_patch_embed
    actual_nsamples = cache["i"]
    _require_samples(actual_nsamples, "visual patch embedding")
    layer_weight_bits = args.visual_w_bits
    layer_weight_sym = not (args.w_asym)
    conv1_gptq = GPTQConv(vision_model.patch_embed.proj.module)
    conv1_gptq.quantizer = quant_utils.WeightQuantizer()
    conv1_gptq.quantizer.configure(
        layer_weight_bits,
        perchannel=True,
        sym=layer_weight_sym,
        mse=args.visual_w_clip,
    )

    def add_batch():
        def tmp(_, inp, out):
            conv1_gptq.add_batch(inp[0].data, out.data)

        return tmp

    handles = []
    handles.append(
        vision_model.patch_embed.proj.module.register_forward_hook(add_batch())
    )
    for j in range(actual_nsamples):
        vision_model.patch_embed(inps[j])
    for h in handles:
        h.remove()
    layer_w_groupsize = args.w_groupsize
    conv1_gptq.fasterquant(
        percdamp=args.percdamp,
        groupsize=layer_w_groupsize,
        actorder=args.act_order,
        static_groups=False,
    )
    quantizers["model.visual.patch_embed.proj.module"] = conv1_gptq.quantizer.cpu()
    conv1_gptq.free()
    del conv1_gptq
    utils.cleanup_memory(verbos=True)
    print("-----GPTQ Quantization visual clip conv1 Done-----")


@torch.no_grad()
def gptq_qwen3vl_fwrd_visual_clip_resblocks(
    model, dataset, dev, dataset_name, args, quantizers
):
    vision_model = model.model.visual
    layers = vision_model.blocks

    inps = [None] * args.nsamples
    cu_seqlens = [None] * args.nsamples
    position_embeddings = [None] * args.nsamples

    cache = {"i": 0}

    def monkey_patched_forward(self, *args, **kwargs):
        idx = cache["i"]
        inps[idx] = args[0]
        cu_seqlens[idx] = kwargs.get("cu_seqlens", None)
        pe = kwargs.get("position_embeddings", None)
        if pe is not None:
            position_embeddings[idx] = tuple(x.detach().cpu() for x in pe)
        else:
            position_embeddings[idx] = None
        cache["i"] += 1
        raise _CatcherSignal

    forward = layers[0].forward
    layers[0].forward = monkey_patched_forward.__get__(layers[0], layers[0].__class__)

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
        layers[0].forward = forward
    actual_nsamples = cache["i"]
    _require_samples(actual_nsamples, "visual encoder blocks")

    outs = [None] * actual_nsamples

    sequential = [
        [
            "attn.qkv.module",
        ],
        ["attn.proj.module"],
        ["mlp.linear_fc1.module"],
    ]
    if args.visual_split:
        sequential.append(["mlp.linear_fc2.L2"])
    else:
        sequential.append(["mlp.linear_fc2.module"])

    def _replay_layer(layer, j):
        pe = None
        if position_embeddings[j] is not None:
            pe = tuple(x.to(inps[j].device) for x in position_embeddings[j])
        return layer(inps[j], cu_seqlens=cu_seqlens[j], position_embeddings=pe)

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
                layer_weight_bits = args.visual_w_bits
                layer_weight_sym = not (args.w_asym)
                gptq[name] = GPTQ(subset[name])
                gptq[name].quantizer = quant_utils.WeightQuantizer()
                gptq[name].quantizer.configure(
                    layer_weight_bits,
                    perchannel=True,
                    sym=layer_weight_sym,
                    mse=args.visual_w_clip,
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
                quantizers["model.visual.blocks.%d.%s" % (i, name)] = gptq[
                    name
                ].quantizer.cpu()
                gptq[name].free()

        for j in range(actual_nsamples):
            outs[j] = _replay_layer(layer, j)

        layers[i] = layer
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps
    utils.cleanup_memory(verbos=True)
    print("\n-----GPTQ Quantization visual clip resblocks Done----")
    return quantizers


def qwen3vl_visual_cross_attention_rtn(model, dev, args, quantizers):
    print("-----Rtn Quantization visual clip cross attention-----")
    subset = quant_utils.find_qlayers(model.visual.merger, layers=[torch.nn.Linear])
    for name in subset:
        layer_weight_bits = args.visual_w_bits
        quantizer = quant_utils.WeightQuantizer()
        quantizer.configure(
            layer_weight_bits,
            perchannel=True,
            sym=not (args.w_asym),
            mse=args.visual_w_clip,
        )
        W = subset[name].weight.data
        quantizer.find_params(W)
        subset[name].weight.data = quantizer.quantize(W).to(subset[name].weight.dtype)
        quantizers["model.visual.merger.%s" % name] = quantizer.cpu()

    for idx, ds_merger in enumerate(model.visual.deepstack_merger_list):
        subset = quant_utils.find_qlayers(ds_merger, layers=[torch.nn.Linear])
        for name in subset:
            layer_weight_bits = args.visual_w_bits
            quantizer = quant_utils.WeightQuantizer()
            quantizer.configure(
                layer_weight_bits,
                perchannel=True,
                sym=not (args.w_asym),
                mse=args.visual_w_clip,
            )
            W = subset[name].weight.data
            quantizer.find_params(W)
            subset[name].weight.data = quantizer.quantize(W).to(
                subset[name].weight.dtype
            )
            quantizers[
                "model.visual.deepstack_merger_list.%d.%s" % (idx, name)
            ] = quantizer.cpu()


def _gptq_sequential(module, collected_inps, sequential, args, quantizer_prefix,
                      quantizers, dev):
    """Run GPTQ on *module* using *collected_inps* with the given sequential schedule."""
    _require_samples(len(collected_inps), quantizer_prefix)
    full = quant_utils.find_qlayers(module, layers=[torch.nn.Linear])
    for names in sequential:
        subset = {n: full[n] for n in names if n in full}
        if not subset:
            continue

        gptq = {}
        for name in subset:
            print(f"{name}", end="  ", flush=True)
            gptq[name] = GPTQ(subset[name])
            gptq[name].quantizer = quant_utils.WeightQuantizer()
            gptq[name].quantizer.configure(
                args.visual_w_bits,
                perchannel=True,
                sym=not args.w_asym,
                mse=args.visual_w_clip,
            )

        def add_batch(name):
            def tmp(_, inp, out):
                gptq[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in subset:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(len(collected_inps)):
            module(collected_inps[j].to(dev))
        for h in handles:
            h.remove()

        for name in subset:
            gptq[name].fasterquant(
                percdamp=args.percdamp,
                groupsize=args.w_groupsize,
                actorder=args.act_order,
                static_groups=False,
            )
            quantizers["%s.%s" % (quantizer_prefix, name)] = (
                gptq[name].quantizer.cpu()
            )
            gptq[name].free()

    del gptq
    torch.cuda.empty_cache()


def gptq_qwen3vl_fwrd_visual_clip_cross_attention(
    model, dataset, dev, dataset_name, args, quantizers
):
    """
    GPTQ for main merger + all deepstack mergers.

    Phase 1 – main merger: Catcher 截获输入（高效，提前中断前向传播）
    Phase 2 – deepstack:   forward hook 截获输入（需完整前向推理，max_new_tokens=1 最小化开销）
    两者均使用真正的 GPTQ 而非 RTN。
    """
    print("-----GPTQ Quantization visual clip cross attention-----")
    vision_model = model.model.visual

    nsamples = args.nsamples
    lt = len(dataset.data)
    merger_sequential = [["linear_fc1.module"], ["linear_fc2.module"]]

    # ===================== Phase 1: main merger (Catcher) =====================
    main_merger = vision_model.merger
    main_inps = [None] * nsamples
    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *args, **kwargs):
            main_inps[cache["i"]] = args[0].detach().cpu()
            cache["i"] += 1
            raise _CatcherSignal

    vision_model.merger = Catcher(main_merger)
    try:
        for i in tqdm.tqdm(range(lt), desc="Collecting main merger inputs"):
            if cache["i"] >= nsamples:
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
        vision_model.merger = main_merger

    main_dev = next(main_merger.parameters()).device
    actual_main = cache["i"]
    _require_samples(actual_main, "main visual merger")
    print(f"\nMain merger GPTQ ({actual_main} samples):", flush=True, end=" ")
    _gptq_sequential(
        main_merger,
        main_inps[:actual_main],
        merger_sequential,
        args,
        "model.visual.merger",
        quantizers,
        main_dev,
    )
    del main_inps

    # =============== Phase 2: deepstack mergers (forward hook) ================
    ds_merger_list = vision_model.deepstack_merger_list
    if len(ds_merger_list) == 0:
        utils.cleanup_memory(verbos=True)
        print("\n-----GPTQ Quantization visual clip cross attention Done-----")
        return

    print("\n-----Collecting deepstack merger inputs via forward hooks-----")
    ds_inps = {idx: [] for idx in range(len(ds_merger_list))}

    hooks = []
    for idx in range(len(ds_merger_list)):
        def _make_hook(midx):
            def _hook(module, inp):
                if len(ds_inps[midx]) < nsamples:
                    ds_inps[midx].append(inp[0].detach().cpu())
            return _hook
        hooks.append(
            ds_merger_list[idx].register_forward_pre_hook(_make_hook(idx))
        )

    saved_max_new_tokens = model.generate_kwargs.get("max_new_tokens", 256)
    model.generate_kwargs["max_new_tokens"] = 1

    collected = 0
    failed = 0
    try:
        for i in tqdm.tqdm(range(lt), desc="Collecting deepstack inputs"):
            if collected >= nsamples:
                break
            if hasattr(model, "use_custom_prompt") and model.use_custom_prompt(
                dataset_name
            ):
                struct = model.build_prompt(dataset.data.iloc[i], dataset=dataset_name)
            else:
                struct = dataset.build_prompt(dataset.data.iloc[i])
            try:
                model.generate(message=struct, dataset=args.dataset_name)
                collected += 1
            except Exception as exc:
                failed += 1
                if failed == 1:
                    logging.warning("DeepStack input collection failed: %s", exc)
    finally:
        model.generate_kwargs["max_new_tokens"] = saved_max_new_tokens
        for h in hooks:
            h.remove()

    for idx, ds_merger in enumerate(ds_merger_list):
        actual_ds = len(ds_inps[idx])
        _require_samples(actual_ds, f"deepstack visual merger {idx}")
        ds_dev = next(ds_merger.parameters()).device
        print(f"\nDeepstack merger {idx} GPTQ ({actual_ds} samples):",
              flush=True, end=" ")
        _gptq_sequential(
            ds_merger,
            ds_inps[idx],
            merger_sequential,
            args,
            "model.visual.deepstack_merger_list.%d" % idx,
            quantizers,
            ds_dev,
        )

    del ds_inps
    utils.cleanup_memory(verbos=True)
    print("\n-----GPTQ Quantization visual clip cross attention Done-----")


def qwen3vl_llm_rtn(model, dev, args, quantizers):
    print("-----Rtn Quantization llm---")
    layers = _get_qwen3_text_model(model).layers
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
            quantizers["model.model.layers.%d.%s" % (i, name)] = quantizer.cpu()
        torch.cuda.empty_cache()


@torch.no_grad()
def gptq_qwen3vl_fwrd_llm(model, dataset, dev, dataset_name, args, quantizers):
    print("-----GPTQ Quantization LLM-----")
    text_model = _get_qwen3_text_model(model.model)
    layers = text_model.layers
    print(
        "LLM GPTQ capture target: "
        f"{text_model.__class__.__name__}.layers "
        f"(n_layers={len(layers)}, first={layers[0].__class__.__name__})"
    )

    use_cache = model.model.config.use_cache
    model.model.config.use_cache = False
    generation_config = getattr(model.model, "generation_config", None)
    generation_use_cache = getattr(generation_config, "use_cache", None)
    if generation_config is not None and generation_use_cache is not None:
        generation_config.use_cache = False

    inps = [None] * args.nsamples
    layer_kwargs = [None] * args.nsamples
    visual_pos_masks = [None] * args.nsamples
    deepstack_visual_embeds = [None] * args.nsamples

    cache = {"i": 0, "text_forward_calls": 0}

    # -- patch text_model.forward to capture DeepStack context --
    orig_text_forward = text_model.forward

    def patched_text_forward(*forward_args, **kwargs):
        cache["text_forward_calls"] += 1
        idx = cache["i"]
        if idx < args.nsamples:
            vpm = kwargs.get("visual_pos_masks", None)
            visual_pos_masks[idx] = _detach_to_cpu(vpm) if vpm is not None else None
            ds = kwargs.get("deepstack_visual_embeds", None)
            deepstack_visual_embeds[idx] = _detach_to_cpu(ds) if ds is not None else None
        return orig_text_forward(*forward_args, **kwargs)

    text_model.forward = patched_text_forward

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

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
        text_model.forward = orig_text_forward

    actual_nsamples = cache["i"]
    print(
        "Collected "
        f"{actual_nsamples}/{args.nsamples} LLM decoder calibration samples "
        f"(text_model.forward calls={cache['text_forward_calls']})."
    )
    _require_samples(
        actual_nsamples,
        "LLM decoder",
        details=(
            f"Capture target was {text_model.__class__.__name__}.layers[0]; "
            f"text_model.forward calls={cache['text_forward_calls']}."
        ),
    )
    outs = [None] * actual_nsamples

    sequential = [
        [
            "self_attn.q_proj.module",
            "self_attn.k_proj.module",
            "self_attn.v_proj.module",
        ],
        ["self_attn.o_proj.module"],
        ["mlp.up_proj.module", "mlp.gate_proj.module"],
    ]
    if args.llm_split:
        sequential.append(["mlp.down_proj.L2"])
    else:
        sequential.append(["mlp.down_proj.module"])

    def _replay_layer(layer, j):
        kwargs = _to_device(layer_kwargs[j], inps[j].device)
        kwargs["past_key_values"] = None
        kwargs["use_cache"] = False
        out = layer(inps[j], **kwargs)
        return out[0] if isinstance(out, tuple) else out

    layer_limit = getattr(args, "debug_llm_layer_limit", None)
    if layer_limit is not None and layer_limit > 0:
        layer_count = min(len(layers), layer_limit)
        print(
            f"Debug LLM layer limit: quantizing first {layer_count}/{len(layers)} layers."
        )
    else:
        layer_count = len(layers)

    for i in range(layer_count):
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
                quantizers["model.model.layers.%d.%s" % (i, name)] = gptq[
                    name
                ].quantizer
                gptq[name].free()

        for j in range(actual_nsamples):
            outs[j] = _replay_layer(layer, j)

            # DeepStack injection: replicate text_model._deepstack_process
            ds_list = deepstack_visual_embeds[j]
            mask = visual_pos_masks[j]
            if ds_list is not None and i < len(ds_list):
                outs[j] = text_model._deepstack_process(
                    outs[j],
                    mask.to(outs[j].device) if mask is not None else None,
                    ds_list[i].to(outs[j].device, outs[j].dtype),
                )

        layers[i] = layer
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.model.config.use_cache = use_cache
    if generation_config is not None and generation_use_cache is not None:
        generation_config.use_cache = generation_use_cache
    utils.cleanup_memory(verbos=True)
    print("\n-----GPTQ Quantization LLM Done-----")
    return quantizers


@torch.no_grad()
def qwen3vl_rtn_gptq_fwrd_plus(model, dataset, dev, dataset_name, args):
    logging.info("-----RTN Or GPTQ Quantization-----")

    quantizers = dict()

    if args.quant_visual_clip:
        if args.visual_w_rtn:
            qwen3vl_visual_clip_rtn(model.model, dev, args, quantizers)
        else:
            gptq_qwen3vl_fwrd_visual_clip_conv1(
                model, dataset, dev, dataset_name, args, quantizers
            )
            gptq_qwen3vl_fwrd_visual_clip_resblocks(
                model, dataset, dev, dataset_name, args, quantizers
            )

    if args.quant_cross_attention:
        if args.visual_w_rtn:
            qwen3vl_visual_cross_attention_rtn(model.model, dev, args, quantizers)
        else:
            gptq_qwen3vl_fwrd_visual_clip_cross_attention(
                model, dataset, dev, dataset_name, args, quantizers
            )

    if args.quant_llm:
        if args.llm_w_rtn:
            qwen3vl_llm_rtn(model.model, dev, args, quantizers)
        else:
            gptq_qwen3vl_fwrd_llm(model, dataset, dev, dataset_name, args, quantizers)
    return quantizers
