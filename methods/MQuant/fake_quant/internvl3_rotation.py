import torch
import tqdm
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

from fake_quant.internvl_rotation import (
    rotate_internvl_attention_inputs,
    rotate_internvl_attention_output,
    rotate_internvl_mlp_input,
    rotate_internvl_mlp_output,
    rotate_internvl_ov_proj,
    rotate_mlp1,
)

from fake_quant.qwen2vl_rotation import (
    rotate_qwen2vl_attention_inputs,
    rotate_qwen2vl_attention_output,
    rotate_qwen2vl_mlp_input,
    rotate_qwen2vl_mlp_output,
    rotate_qwen2vl_ov_proj,
)


def rotate_internvl3_embeddings(model, Q) -> None:
    Q = Q.to(model.language_model.model.embed_tokens.weight.device)
    dtype = model.language_model.model.embed_tokens.weight.data.dtype
    W_ = model.language_model.model.embed_tokens.weight.data.to(dtype=torch.float64)
    model.language_model.model.embed_tokens.weight.data = torch.matmul(W_, Q).to(
        dtype=dtype
    )

    Q = Q.to(model.mlp1[3].weight.device)
    W_ = model.mlp1[3].weight.data.to(dtype=torch.float64)
    model.mlp1[3].weight.data = torch.matmul(Q.T, W_).to(dtype=dtype)
    if model.mlp1[3].bias is not None:
        b = model.mlp1[3].bias.data.to(dtype=torch.float64)
        model.mlp1[3].bias.data = torch.matmul(b, Q).to(dtype=dtype)


def rotate_internvl3_head(model, Q: torch.Tensor) -> None:
    Q = Q.to(model.language_model.lm_head.weight.device)
    dtype = model.language_model.lm_head.weight.data.dtype
    W_ = model.language_model.lm_head.weight.data.to(dtype=torch.float64)
    model.language_model.lm_head.weight.data = torch.matmul(W_, Q).to(dtype=dtype)


def fuse_internvl3_layer_norms(model, args):
    print("fuse internvl3 layer norms")

    if not args.no_fuse_visual_clip:
        bake_mean_into_conv(model.model.vision_model.embeddings.patch_embedding)
        dtype = model.model.vision_model.embeddings.class_embedding.data.dtype
        model.model.vision_model.embeddings.class_embedding.data = (
            model.model.vision_model.embeddings.class_embedding.data
            - model.model.vision_model.embeddings.class_embedding.data.double().mean(
                dim=-1, keepdim=True
            )
        ).to(dtype)
        model.model.vision_model.embeddings.position_embedding.data = (
            model.model.vision_model.embeddings.position_embedding.data
            - model.model.vision_model.embeddings.position_embedding.data.double().mean(
                dim=-1, keepdim=True
            )
        ).to(dtype)

        for layer in model.model.vision_model.encoder.layers:
            fuse_ln_linear(layer.norm1, [layer.attn.qkv])
            fuse_ln_linear(layer.norm2, [layer.mlp.fc1])
            bake_mean_into_linear(layer.attn.proj)
            bake_mean_into_linear(layer.mlp.fc2)

        module_util.replace_modules(
            model.model.vision_model.encoder.layers,
            torch.nn.LayerNorm,
            lambda _: module_util.RMSN(
                model.model.vision_model.encoder.config.hidden_size, eps=1e-6
            ),
            replace_layers=False,
        )

    if not args.no_fuse_visual_cross_attn:
        fuse_ln_linear(model.model.mlp1[0], [model.model.mlp1[1]])
        module_util.replace_modules(
            model.model.mlp1,
            torch.nn.LayerNorm,
            lambda _: module_util.RMSN(
                model.model.vision_model.encoder.config.hidden_size
                * int(1 / model.model.config.downsample_ratio) ** 2,
                eps=1e-6,
            ),
            replace_layers=False,
        )

    if not args.no_fuse_llm:
        for layer in model.model.language_model.model.layers:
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

        fuse_ln_linear(
            model.model.language_model.model.norm,
            [model.model.language_model.lm_head],
        )


@torch.inference_mode()
def rotate_internvl3_model(model, args):
    """
    model: InternVLChatModel (i.e. wrapper.model from VLMEvalKit)
    Vision part uses InternViT (same as InternVL2).
    LLM part uses Qwen2 (same structure as Qwen2VL's LLM).
    """
    print("rotate model")

    if args.rotate_visual_clip:
        num_heads = model.config.vision_config.num_attention_heads
        head_dim = model.config.vision_config.hidden_size // num_heads
        Q_v = get_orthogonal_matrix(
            model.config.vision_config.hidden_size, args.rotate_mode
        )

        rotate_conv(
            model.vision_model.embeddings.patch_embedding,
            Q_v,
            model.config.vision_config.hidden_size,
        )
        dtype = model.vision_model.embeddings.position_embedding.data.dtype
        model.vision_model.embeddings.position_embedding.data = torch.matmul(
            model.vision_model.embeddings.position_embedding.data.double(), Q_v
        ).to(dtype)
        model.vision_model.embeddings.class_embedding.data = torch.matmul(
            model.vision_model.embeddings.class_embedding.data.double(), Q_v
        ).to(dtype)

        for layer in tqdm.tqdm(
            model.vision_model.encoder.layers,
            unit="layer",
            desc="Rotating Visual CLIP",
        ):
            rotate_internvl_attention_inputs(layer, Q_v, is_visual=True)
            rotate_internvl_attention_output(layer, Q_v, is_visual=True)
            rotate_internvl_mlp_input(layer, Q_v, is_visual=True)
            rotate_internvl_mlp_output(layer, Q_v, True, args.online_visual_hadamard)
            rotate_internvl_ov_proj(layer, num_heads, head_dim, is_visual=True)

        rotate_mlp1(model, Q_v)
        utils.cleanup_memory()

    if args.rotate_visual_cross_attn:
        print("\n Rotating Visual Cross Attention \n")
        pass

    if args.rotate_llm:
        llm_config = model.config.llm_config

        if args.online_llm_hadamard:
            llm_config.need_pad = False
            from fake_quant.hadamard_utils import auto_pad_size

            new_intermediate_size = auto_pad_size(llm_config.intermediate_size)
            if new_intermediate_size != llm_config.intermediate_size:
                for name, module in model.language_model.named_modules():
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
                        parent_name = (
                            name.rsplit(".", 1)[0] if "." in name else ""
                        )
                        if parent_name:
                            parent = dict(model.language_model.named_modules())[
                                parent_name
                            ]
                            setattr(parent, name.split(".")[-1], new_module)
                        else:
                            setattr(model.language_model, name, new_module)
                llm_config.intermediate_size = new_intermediate_size
                llm_config.need_pad = True

        Q = get_orthogonal_matrix(llm_config.hidden_size, args.rotate_mode)

        num_attention_heads = llm_config.num_attention_heads
        num_key_value_heads = llm_config.num_key_value_heads
        head_dim = getattr(llm_config, "head_dim", llm_config.hidden_size // num_attention_heads)

        rotate_internvl3_embeddings(model, Q)
        rotate_internvl3_head(model, Q)
        utils.cleanup_memory()

        for layer in tqdm.tqdm(
            model.language_model.model.layers,
            unit="layer",
            desc="LLM Rotating",
        ):
            layer_device = next(layer.parameters()).device
            Q_layer = Q.to(layer_device)
            rotate_qwen2vl_attention_inputs(layer, Q_layer)
            rotate_qwen2vl_attention_output(layer, Q_layer)
            rotate_qwen2vl_mlp_input(layer, Q_layer)
            rotate_qwen2vl_mlp_output(layer, Q_layer, False, args.online_llm_hadamard)
            rotate_qwen2vl_ov_proj(
                layer, num_attention_heads, head_dim, is_visual=False
            )
        utils.cleanup_memory()
