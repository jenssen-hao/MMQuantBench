"""Single-step CUDA Graph under HF generate, shared by all precisions.

The original prefill supplies real image features and mRoPE deltas. A static
Transformers cache is reset by generate for every invocation. Decode uses the
same SDPA, explicit causal mask and mRoPE positions, with input buffers copied
before each graph replay. Capturing never includes image/prefill computation.
"""
import torch


class DecodeGraph:
    def __init__(self, model, original):
        self.model = model
        self.original = original
        self.graphs = {}
        self.variant = "bf16"
        self.enabled = True
        self.allow_capture = True
        self.captures = 0
        self.replays = 0

    def __call__(self, *args, **kwargs):
        ids = kwargs.get("input_ids")
        if args or ids is None or ids.shape != (1, 1) or not self.enabled:
            return self.original(*args, **kwargs)
        cache = kwargs["past_key_values"]
        if type(cache).__name__ != "StaticCache":
            raise TypeError("graph decode requires a real Transformers StaticCache")
        if kwargs.get("pixel_values") is not None or kwargs.get("pixel_values_videos") is not None:
            raise AssertionError("decode must not rerun the visual encoder")
        capacity = cache.layers[0].max_cache_len
        key = (self.variant, id(cache), capacity)
        if key not in self.graphs:
            if not self.allow_capture:
                raise RuntimeError("graph capture attempted in a measured run")
            static_ids = ids.clone()
            static_pos = kwargs["cache_position"].clone()
            # Position calculation exactly matches Qwen3VLModel's decode branch.
            rope_delta = self.model.model.rope_deltas
            position_ids = (static_pos[0] + rope_delta).view(1,1,1).expand(3,1,1).contiguous()
            positions = torch.arange(capacity, device=ids.device)
            mask = (positions <= static_pos[0]).view(1,1,1,capacity)
            call = dict(kwargs)
            call.update(input_ids=static_ids, cache_position=static_pos,
                        position_ids=position_ids, attention_mask=mask,
                        image_grid_thw=None, video_grid_thw=None)
            reference = self.original(**kwargs).logits.clone()
            explicit = self.original(**call).logits
            torch.testing.assert_close(explicit, reference, rtol=0, atol=0,
                                       msg="explicit static mask/mRoPE differs from HF")
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                # Prime libraries and allocators before capture. All writes are to
                # the current cache slot, so the prefill prefix is preserved.
                for _ in range(2):
                    self.original(**call)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                # Compute mask/positions on-device using the mutable position.
                position_ids.copy_((static_pos[0] + rope_delta).view(1,1,1).expand(3,1,1))
                torch.le(positions, static_pos[0], out=mask.view(-1))
                output = self.original(**call)
            # CUDA Graph retains addresses, not Python owners, for tensors
            # allocated outside capture. Keep every such input/mask alive.
            self.graphs[key] = (graph, static_ids, static_pos, output, rope_delta, call, positions)
            self.captures += 1
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output.logits, reference, rtol=0, atol=0,
                                       msg="captured decode differs from eager")
        graph, static_ids, static_pos, output, delta, call, positions = self.graphs[key]
        # mRoPE delta can change for a different image of the same input length.
        if delta.data_ptr() != self.model.model.rope_deltas.data_ptr():
            delta.copy_(self.model.model.rope_deltas)
        static_ids.copy_(ids)
        static_pos.copy_(kwargs["cache_position"])
        graph.replay()
        self.replays += 1
        return output


def install_graph_decode(model):
    if hasattr(model, "decode_graph"):
        return
    controller = DecodeGraph(model, model.forward)
    # Keep an explicit signature for GenerationMixin's model-kwargs validation.
    original = model.forward
    import functools
    @functools.wraps(original)
    def forward(*args, **kwargs):
        return controller(*args, **kwargs)
    model.forward = forward
    model.decode_graph = controller
    model.generation_config.cache_implementation = "static"
    model.generation_config.disable_compile = True
    get_cache = model._get_cache
    def fixed_cache(cache_implementation, batch_size, max_cache_len, model_kwargs):
        if batch_size != 1 or max_cache_len > 335:
            raise ValueError("this runner requires batch=1 and cache capacity <=335")
        return get_cache(cache_implementation, batch_size, 335, model_kwargs)
    model._get_cache = fixed_cache


def set_graph_variant(model, variant):
    model.decode_graph.variant = variant
