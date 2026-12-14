"""Deterministic sample selection shared by calibration stages."""
def select_indices(dataset_size, count, mode="floor_linspace"):
    if not 1 <= count <= dataset_size:
        raise ValueError(f"Cannot select {count} samples from {dataset_size}")
    if mode == "first_n":
        return list(range(count))
    if mode != "floor_linspace":
        raise ValueError(f"Unknown selection rule: {mode}")
    if count == 1:
        return [0]
    return [i * (dataset_size - 1) // (count - 1) for i in range(count)]
