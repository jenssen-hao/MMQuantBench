# Support both repository-root module commands and direct script execution.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deployment.operator.qwen3vl_linear_shapes import QWEN3VL_LINEAR_KEYS, QWEN3VL_LINEAR_SHAPES
from deployment.operator.scripts.run_repeats import shape_directory_name


EXPECTED_SHAPES = {
    "qkv4b": (2560, 6144),
    "o4b": (4096, 2560),
    "gateup4b": (2560, 19456),
    "down4b": (9728, 2560),
    "qkv8b": (4096, 6144),
    "o8b": (4096, 4096),
    "gateup8b": (4096, 24576),
    "down8b": (12288, 4096),
    "qkv32b": (5120, 10240),
    "o32b": (8192, 5120),
    "gateup32b": (5120, 51200),
    "down32b": (25600, 5120),
}


def test_qwen3vl_fused_linear_shapes_match_local_weights() -> None:
    assert set(QWEN3VL_LINEAR_KEYS) == set(EXPECTED_SHAPES)
    assert {
        key: (shape.k, shape.n) for key, shape in QWEN3VL_LINEAR_SHAPES.items()
    } == EXPECTED_SHAPES


def test_only_model_down_shapes_enable_mquant_hadamard() -> None:
    enabled = {
        key
        for key, shape in QWEN3VL_LINEAR_SHAPES.items()
        if shape.mquant_down_hadamard
    }
    assert enabled == {"down4b", "down8b", "down32b"}


def test_shape_directories_include_model_linear_and_mkn() -> None:
    directories = {
        key: shape_directory_name(key, 4096) for key in QWEN3VL_LINEAR_KEYS
    }
    assert len(set(directories.values())) == 12
    assert directories["qkv4b"] == "qwen3vl4b_qkv_proj_m4096_k2560_n6144"
    assert directories["down8b"] == "qwen3vl8b_down_proj_m4096_k12288_n4096"
    assert directories["gateup32b"] == "qwen3vl32b_gateup_m4096_k5120_n51200"


def main() -> None:
    """Run the dependency-free checks when invoked directly from the README."""
    test_qwen3vl_fused_linear_shapes_match_local_weights()
    test_only_model_down_shapes_enable_mquant_hadamard()
    test_shape_directories_include_model_linear_and_mkn()
    print("All Qwen3-VL Linear shape checks passed.")


if __name__ == "__main__":
    main()
