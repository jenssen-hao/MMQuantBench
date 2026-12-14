"""Smoke/invariant checks for benchmark_all's modular QQQ algorithm targets."""

import torch

from deployment.operator import benchmark_all


TARGETS = (
    "bf16",
    "mbq_qig_w4a8_qqq",
    "masquant_w4a8_qqq",
    "masquant_cmc_w4a8_qqq",
    "mquant_w4a8_qqq",
)
PREFIXES = TARGETS[1:]


@torch.inference_mode()
def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    benchmark_all._load_operator_backends()
    benchmark_all.BENCHMARK_COOLDOWN_SECONDS = 0.0
    benchmark_all.BENCHMARK_MIN_WARMUP_SECONDS = 0.0
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(2026)
    # O-Proj covers the ordinary path; Down covers normalized Hadamard and K=12288.
    for layer_key in ("o", "down"):
        row = benchmark_all.benchmark_shape(
            benchmark_all.LAYERS[layer_key],
            17,
            128,
            1,
            2,
            device,
            TARGETS,
            0.02,
            16,
            1,
        )
        assert row["w4a8_qqq_fused_dequant"] == 1
        for prefix in PREFIXES:
            e2e = float(row[f"{prefix}_e2e_ms"])
            assert e2e > 0
            assert float(row[f"{prefix}_dequant_ms"]) == 0
            stages = ["transform", "quant", "gemm", "dequant", "output"]
            if prefix == "masquant_cmc_w4a8_qqq":
                stages.insert(-1, "cmc")
            breakdown = sum(
                float(row[f"{prefix}_breakdown_{stage}_ms"])
                for stage in stages
            )
            assert abs(breakdown - e2e) <= max(1e-6, e2e * 1e-5)
        assert row["masquant_cmc_w4a8_qqq_rank"] == 96
        assert row["masquant_cmc_w4a8_qqq_active_branches"] == 2
        assert row["masquant_w4a8_qqq_token_sizes"] == "6:6:5"
        if layer_key == "down":
            assert float(row["mquant_w4a8_qqq_hadamard_total_ms"]) > 0
        else:
            assert float(row["mquant_w4a8_qqq_hadamard_total_ms"]) == 0
    print("benchmark_all QQQ W4A8 algorithm integration checks passed.")


if __name__ == "__main__":
    main()
