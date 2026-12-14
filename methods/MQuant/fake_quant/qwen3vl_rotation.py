import torch
import tqdm
import typing
from fake_quant.rotation_utils import (
    fuse_ln_linear,
    bake_mean_into_conv,
    bake_mean_into_linear,
    rotate_conv,
)
from fake_quant.rotation_utils import get_orthogonal_matrix
from fake_quant import module_util
from fake_quant import utils
from fake_quant.hadamard_utils import apply_exact_had_to_linear


def patch_qwen3_for_mquant_compat(model):
    """
    Patch Qwen3VLForConditionalGeneration so MQuant helpers can access
    sub-modules via the same attribute paths used for Qwen2-VL / 2.5-VL.

    After patching:
      model.visual              → Qwen3VLVisionModel
      model.model.embed_tokens  → text backbone embed_tokens
      model.model.layers        → text backbone layers
      model.model.norm          → text backbone final norm
      model.config.hidden_size  → text_config.hidden_size  (and similar)
    """
    base_model = model.model                   # Qwen3VLModel
    text_model = base_model.language_model     # Qwen3VLTextModel
    text_config = model.config.text_config

    model.visual = base_model.visual
    base_model.model = text_model
    base_model.embed_tokens = text_model.embed_tokens
    base_model.layers = text_model.layers
    base_model.norm = text_model.norm
    if hasattr(text_model, "rotary_emb"):
        base_model.rotary_emb = text_model.rotary_emb

    for key in (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rms_norm_eps",
        "use_cache",
    ):
        if hasattr(text_config, key):
            setattr(model.config, key, getattr(text_config, key))

    if not hasattr(model.config, "need_pad"):
        model.config.need_pad = False


def fuse_merger_linear(
    layernorm: torch.nn.Module, linear_layers: typing.Iterable[torch.nn.Linear]
) -> None:
    """
    Fuse LayerNorm scaling into adjacent linear blocks when the LayerNorm
    dimension differs from the linear input dimension (spatial merge case).
    """
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype

        W_ = linear.weight.data.double()
        w_o, w_i = W_.shape
        size = layernorm.weight.shape[0]
        linear.weight.data = (
            (W_.view(w_o, -1, size) * layernorm.weight.double())
            .to(linear_dtype)
            .view(w_o, w_i)
        )

        if hasattr(layernorm, "bias") and layernorm.bias is not None:
            if linear.bias is None:
                linear.bias = torch.nn.Parameter(
                    torch.zeros(linear.out_features, dtype=torch.float64).to(W_)
                )
            linear.bias.data = linear.bias.data.double() + torch.matmul(
                W_.view(w_o, -1, size), layernorm.bias.double()
            ).sum(dim=-1)
            linear.bias.data = linear.bias.data.to(linear_dtype)

    layernorm.weight.data = torch.ones_like(layernorm.weight.data)
    if hasattr(layernorm, "bias") and layernorm.bias is not None:
        layernorm.bias.data = torch.zeros_like(layernorm.bias.data)


# ---------------------------------------------------------------------------
# Fuse
# ---------------------------------------------------------------------------


def fuse_qwen3vl_layer_norms(model, args):
    """
    Fuse LayerNorm weights into adjacent linear layers, then replace with RMSN.

    Calling convention (same as Qwen2-VL / 2.5-VL):
        model        = VLMEvalKit wrapper  (model.model = ForConditionalGeneration)
        model.model  = Qwen3VLForConditionalGeneration  (already patched)
    """
    print("fuse qwen3vl layer norms")

    # ---- visual encoder ----
    if not args.no_fuse_visual_clip:
        bake_mean_into_conv(model.model.visual.patch_embed.proj)
        for layer in model.model.visual.blocks:
            fuse_ln_linear(layer.norm1, [layer.attn.qkv])
            fuse_ln_linear(layer.norm2, [layer.mlp.linear_fc1])

            bake_mean_into_linear(layer.attn.proj)
            bake_mean_into_linear(layer.mlp.linear_fc2)

        module_util.replace_modules(
            model.model.visual.blocks,
            torch.nn.LayerNorm,
            lambda _: module_util.RMSN(
                model.model.visual.patch_embed.embed_dim, eps=1e-6
            ),
            replace_layers=False,
        )

    # ---- merger (main + deepstack) ----
    if not args.no_fuse_visual_cross_attn:
        # main merger (use_postshuffle_norm=False → norm dim < linear input dim)
        fuse_merger_linear(
            model.model.visual.merger.norm,
            [model.model.visual.merger.linear_fc1],
        )
        module_util.replace_modules(
            model.model.visual.merger,
            torch.nn.LayerNorm,
            lambda _: module_util.RMSN(
                model.model.visual.patch_embed.embed_dim,
                eps=1e-6,
            ),
            replace_layers=False,
        )

        # deepstack mergers (use_postshuffle_norm=True → norm dim == linear input dim)
        merge_size = model.model.visual.spatial_merge_size
        ds_norm_dim = model.model.visual.patch_embed.embed_dim * (merge_size ** 2)
        for ds_merger in model.model.visual.deepstack_merger_list:
            fuse_ln_linear(ds_merger.norm, [ds_merger.linear_fc1])
            module_util.replace_modules(
                ds_merger,
                torch.nn.LayerNorm,
                lambda _: module_util.RMSN(ds_norm_dim, eps=1e-6),
                replace_layers=False,
            )

    # ---- LLM decoder ----
    if not args.no_fuse_llm:
        for layer in model.model.model.layers:
            fuse_ln_linear(
                layer.input_layernorm,
                [
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                ],
            )
            fuse_ln_linear(
                layer.post_attention_layernorm,
                [layer.mlp.gate_proj, layer.mlp.up_proj],
            )

        fuse_ln_linear(model.model.model.norm, [model.model.lm_head])


# ---------------------------------------------------------------------------
# Per-layer rotation helpers
# ---------------------------------------------------------------------------


def rotate_qwen3vl_attention_inputs(layer, Q, is_visual=False) -> None:
    layer_list = (
        [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]
        if not is_visual
        else [layer.attn.qkv]
    )
    for W in layer_list:
        dtype = W.weight.dtype
        W_ = W.weight.to(dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(dtype=dtype)


def rotate_qwen3vl_attention_output(layer, Q, is_visual=False) -> None:
    W = layer.attn.proj if is_visual else layer.self_attn.o_proj

    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(dtype=dtype)
    if W.bias is not None:
        b = W.bias.data.to(dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(dtype=dtype)


def rotate_qwen3vl_mlp_input(layer, Q, is_visual=False) -> None:
    if is_visual:
        mlp_inputs = [layer.mlp.linear_fc1]
    else:
        mlp_inputs = [layer.mlp.gate_proj, layer.mlp.up_proj]
    for W in mlp_inputs:
        dtype = W.weight.dtype
        W_ = W.weight.data.to(dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(dtype=dtype)


def rotate_qwen3vl_mlp_output(layer, Q, is_visual=False, online_hadamard=False):
    out_layer = layer.mlp.linear_fc2 if is_visual else layer.mlp.down_proj

    dtype = out_layer.weight.data.dtype
    W_ = out_layer.weight.data.to(dtype=torch.float64)
    out_layer.weight.data = torch.matmul(Q.T, W_).to(dtype=dtype)

    if online_hadamard:
        apply_exact_had_to_linear(out_layer, had_dim=-1, output=False)

    if out_layer.bias is not None:
        b = out_layer.bias.data.to(dtype=torch.float64)
        out_layer.bias.data = torch.matmul(Q.T, b).to(dtype=dtype)


def rotate_qwen3vl_ov_proj(layer, head_num, head_dim, is_visual=False):
    if is_visual:
        qkv = layer.attn.qkv
        o_proj = layer.attn.proj

        q_weight, k_weight, v_weight = qkv.weight.data.chunk(3)

        Q = get_orthogonal_matrix(head_dim, mode="hadamard")
        dtype = v_weight.dtype
        W_ = v_weight.to(dtype=torch.float64).T.reshape(-1, head_num, head_dim)

        v_weight = (
            torch.matmul(W_, Q).reshape(-1, head_num * head_dim).T.to(dtype=dtype)
        )

        qkv.weight.data = torch.cat([q_weight, k_weight, v_weight], 0).contiguous()
        if qkv.bias is not None:
            q_bias, k_bias, v_bias = qkv.bias.data.chunk(3)
            v_bias = v_bias.to(dtype=torch.float64).reshape(head_num, head_dim)
            v_bias = torch.matmul(v_bias, Q).to(dtype=dtype).reshape(-1)
            qkv.bias.data = torch.cat([q_bias, k_bias, v_bias], -1).contiguous()

        W_ = o_proj.weight.data.to(dtype=torch.float64).reshape(-1, head_num, head_dim)
        o_proj.weight.data = (
            torch.matmul(W_, Q).reshape(-1, head_num * head_dim).to(dtype=dtype)
        )
    else:
        v_proj = layer.self_attn.v_proj
        o_proj = layer.self_attn.o_proj
        apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
        apply_exact_had_to_linear(o_proj, had_dim=head_dim, output=False)


# ---------------------------------------------------------------------------
# Merger rotation helpers
# ---------------------------------------------------------------------------


def rotate_visual_merger(model, Q: torch.Tensor) -> None:
    """Rotate the main merger's input-side linear with visual Q."""
    merger_fc1 = model.visual.merger.linear_fc1
    dtype = merger_fc1.weight.dtype

    q_shape = Q.shape[0]
    o_shape, i_shape = merger_fc1.weight.shape

    W_ = merger_fc1.weight.to(dtype=torch.float64).reshape(o_shape, -1, q_shape)
    merger_fc1.weight.data = (
        torch.matmul(W_, Q).to(dtype=dtype).reshape(o_shape, i_shape).contiguous()
    )


def rotate_deepstack_merger_input(merger, Q: torch.Tensor) -> None:
    """Rotate a single deepstack merger's input-side linear with visual Q."""
    fc1 = merger.linear_fc1
    dtype = fc1.weight.dtype

    q_shape = Q.shape[0]
    o_shape, i_shape = fc1.weight.shape

    W_ = fc1.weight.to(dtype=torch.float64).reshape(o_shape, -1, q_shape)
    fc1.weight.data = (
        torch.matmul(W_, Q).to(dtype=dtype).reshape(o_shape, i_shape).contiguous()
    )


def _rotate_merger_output(linear, Q: torch.Tensor) -> None:
    """Rotate a merger's output-side linear (linear_fc2) with LLM Q."""
    Q_dev = Q.to(linear.weight.device)
    dtype = linear.weight.dtype
    W_ = linear.weight.data.to(dtype=torch.float64)
    linear.weight.data = torch.matmul(Q_dev.T, W_).to(dtype=dtype)
    if linear.bias is not None:
        b = linear.bias.data.to(dtype=torch.float64)
        linear.bias.data = torch.matmul(b, Q_dev).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Embedding / head rotation
# ---------------------------------------------------------------------------


def rotate_qwen3vl_embeddings(model, Q) -> None:
    """Rotate text embeddings and all merger outputs into rotated LLM space."""
    # text embedding tokens
    Q = Q.to(model.model.embed_tokens.weight.device)
    dtype = model.model.embed_tokens.weight.data.dtype
    W_ = model.model.embed_tokens.weight.data.to(dtype=torch.float64)
    model.model.embed_tokens.weight.data = torch.matmul(W_, Q).to(dtype=dtype)

    # main merger output → LLM hidden space
    _rotate_merger_output(model.visual.merger.linear_fc2, Q)

    # deepstack merger outputs → also LLM hidden space
    for ds_merger in model.visual.deepstack_merger_list:
        _rotate_merger_output(ds_merger.linear_fc2, Q)


def rotate_qwen3vl_head(model, Q: torch.Tensor) -> None:
    dtype = model.lm_head.weight.data.dtype
    W_ = model.lm_head.weight.data.to(dtype=torch.float64)
    model.lm_head.weight.data = torch.matmul(W_, Q.to(W_.device)).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Top-level rotate entry point
# ---------------------------------------------------------------------------


@torch.no_grad()
def rotate_qwen3vl_model(model, args):
    """
    Rotate Qwen3-VL model weights for quantization-friendly distributions.

    Calling convention (same as Qwen2-VL / 2.5-VL):
        model = Qwen3VLForConditionalGeneration  (already patched)
        Called as  rotate_qwen3vl_model(wrapper.model, args)
    """
    print("rotate qwen3vl model")

    # ---- visual encoder ----
    if args.rotate_visual_clip:
        num_heads = model.visual.blocks[0].attn.num_heads
        head_dim = model.visual.blocks[0].attn.qkv.in_features // num_heads
        Q_v = get_orthogonal_matrix(
            model.visual.blocks[0].attn.qkv.in_features, args.rotate_mode
        )

        rotate_conv(
            model.visual.patch_embed.proj,
            Q_v,
            model.visual.blocks[0].attn.qkv.in_features,
        )

        for layer in tqdm.tqdm(
            model.visual.blocks,
            unit="layer",
            desc="Rotating Qwen3-VL Visual Encoder",
        ):
            rotate_qwen3vl_attention_inputs(layer, Q_v, is_visual=True)
            rotate_qwen3vl_attention_output(layer, Q_v, is_visual=True)
            rotate_qwen3vl_mlp_input(layer, Q_v, is_visual=True)
            rotate_qwen3vl_mlp_output(
                layer, Q_v, True, args.online_visual_hadamard,
            )
            rotate_qwen3vl_ov_proj(layer, num_heads, head_dim, is_visual=True)

        rotate_visual_merger(model, Q_v)

        for ds_merger in model.visual.deepstack_merger_list:
            rotate_deepstack_merger_input(ds_merger, Q_v)

        utils.cleanup_memory()

    # ---- visual cross attention (placeholder) ----
    if args.rotate_visual_cross_attn:
        print("\n Rotating Visual Cross Attention \n")
        pass

    # ---- LLM decoder ----
    if args.rotate_llm:
        if args.online_llm_hadamard:
            model.config.need_pad = False
            from fake_quant.hadamard_utils import auto_pad_size

            new_intermediate_size = auto_pad_size(model.config.intermediate_size)
            if new_intermediate_size != model.config.intermediate_size:
                for name, module in model.named_modules():
                    if "down_proj" in name and isinstance(module, torch.nn.Linear):
                        new_module = torch.nn.Linear(
                            new_intermediate_size,
                            module.out_features,
                            bias=module.bias is not None,
                            dtype=module.weight.dtype,
                        ).to(module.weight.device)
                        with torch.no_grad():
                            new_module.weight[:, : module.in_features] = (
                                module.weight.data
                            )
                            if module.bias is not None:
                                new_module.bias.copy_(module.bias)
                        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
                        if parent_name:
                            parent = dict(model.named_modules())[parent_name]
                            setattr(parent, name.split(".")[-1], new_module)
                        else:
                            setattr(model, name, new_module)
                model.config.intermediate_size = new_intermediate_size
                model.config.need_pad = True

        Q = get_orthogonal_matrix(model.config.hidden_size, args.rotate_mode)

        num_attention_heads = model.config.num_attention_heads
        model_dim = model.config.hidden_size
        head_dim = getattr(model.config, "head_dim", model_dim // num_attention_heads)

        rotate_qwen3vl_embeddings(model, Q)
        rotate_qwen3vl_head(model, Q)
        utils.cleanup_memory()

        for layer in tqdm.tqdm(
            model.model.layers, unit="layer", desc="LLM Rotating"
        ):
            layer_device = next(layer.parameters()).device
            Q = Q.to(layer_device)
            rotate_qwen3vl_attention_inputs(layer, Q)
            rotate_qwen3vl_attention_output(layer, Q)
            rotate_qwen3vl_mlp_input(layer, Q)
            rotate_qwen3vl_mlp_output(layer, Q, False, args.online_llm_hadamard)
            rotate_qwen3vl_ov_proj(
                layer, num_attention_heads, head_dim, is_visual=False
            )
        utils.cleanup_memory()
