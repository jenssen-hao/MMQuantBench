import torch


def _detach_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(_detach_cpu(item) for item in value)
    if isinstance(value, list):
        return [_detach_cpu(item) for item in value]
    if isinstance(value, dict):
        return {key: _detach_cpu(item) for key, item in value.items()}
    return value


def _pad_tensor(key, tensor, current_length, target_length):
    if current_length == target_length:
        return tensor
    pad_length = target_length - current_length
    if pad_length < 0:
        raise ValueError("Calibration tensors must not be truncated during accumulation")

    if key == "position_ids" and tensor.ndim == 3 and tensor.shape[-1] == current_length:
        padding = tensor.new_zeros((*tensor.shape[:-1], pad_length))
        return torch.cat((tensor, padding), dim=-1)

    if tensor.ndim >= 2 and tensor.shape[1] == current_length:
        fill_value = -100 if key == "labels" else 0
        padding = tensor.new_full(
            (tensor.shape[0], pad_length, *tensor.shape[2:]),
            fill_value,
        )
        return torch.cat((tensor, padding), dim=1)
    return tensor


def _pad_value(key, value, current_length, target_length):
    if isinstance(value, torch.Tensor):
        return _pad_tensor(key, value, current_length, target_length)
    if isinstance(value, tuple):
        return tuple(_pad_value(key, item, current_length, target_length) for item in value)
    if isinstance(value, list):
        return [_pad_value(key, item, current_length, target_length) for item in value]
    if isinstance(value, dict):
        return {
            child_key: _pad_value(child_key, item, current_length, target_length)
            for child_key, item in value.items()
        }
    return value


def _concat_value(key, first, second):
    if isinstance(first, torch.Tensor):
        dim = 1 if key == "position_ids" and first.ndim == 3 else 0
        return torch.cat((first, second), dim=dim)
    if isinstance(first, tuple):
        if len(first) != len(second):
            raise ValueError(f"Mismatched tuple length for calibration key {key}")
        return tuple(_concat_value(key, a, b) for a, b in zip(first, second))
    if isinstance(first, list):
        if len(first) != len(second):
            raise ValueError(f"Mismatched list length for calibration key {key}")
        return [_concat_value(key, a, b) for a, b in zip(first, second)]
    if isinstance(first, dict):
        if first.keys() != second.keys():
            raise ValueError(f"Mismatched nested calibration keys for {key}")
        return {child_key: _concat_value(child_key, first[child_key], second[child_key]) for child_key in first}
    if first != second:
        raise ValueError(f"Cannot merge non-tensor calibration value for {key}")
    return first


def merge_prompt_batches(accumulated, current):
    """Pad two prompt batches to a common sequence length and concatenate them."""
    current_inputs, current_kwargs = map(_detach_cpu, current)
    if accumulated is None:
        return current_inputs, current_kwargs

    accumulated_inputs, accumulated_kwargs = accumulated
    old_length = accumulated_inputs["inputs_embeds"].shape[1]
    new_length = current_inputs["inputs_embeds"].shape[1]
    target_length = max(old_length, new_length)

    accumulated_inputs = _pad_value("prompt_inputs", accumulated_inputs, old_length, target_length)
    accumulated_kwargs = _pad_value("prompt_kwargs", accumulated_kwargs, old_length, target_length)
    current_inputs = _pad_value("prompt_inputs", current_inputs, new_length, target_length)
    current_kwargs = _pad_value("prompt_kwargs", current_kwargs, new_length, target_length)

    if accumulated_inputs.keys() != current_inputs.keys():
        raise ValueError("Mismatched prompt input keys across calibration micro-batches")
    if accumulated_kwargs.keys() != current_kwargs.keys():
        raise ValueError("Mismatched prompt kwarg keys across calibration micro-batches")

    merged_inputs = {
        key: _concat_value(key, accumulated_inputs[key], current_inputs[key])
        for key in accumulated_inputs
    }
    merged_kwargs = {
        key: _concat_value(key, accumulated_kwargs[key], current_kwargs[key])
        for key in accumulated_kwargs
    }
    return merged_inputs, merged_kwargs


def shuffle_prompt_batch(prompt_inputs, prompt_kwargs, seed):
    batch_size = prompt_inputs["inputs_embeds"].shape[0]
    permutation = torch.randperm(batch_size, generator=torch.Generator().manual_seed(seed))

    def permute(key, value):
        if isinstance(value, torch.Tensor):
            if key == "position_ids" and value.ndim == 3:
                return value[:, permutation]
            return value[permutation]
        if isinstance(value, tuple):
            return tuple(permute(key, item) for item in value)
        if isinstance(value, list):
            return [permute(key, item) for item in value]
        if isinstance(value, dict):
            return {child_key: permute(child_key, item) for child_key, item in value.items()}
        return value

    return (
        {key: permute(key, value) for key, value in prompt_inputs.items()},
        {key: permute(key, value) for key, value in prompt_kwargs.items()},
    )
