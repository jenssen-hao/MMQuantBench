"""Reproduce the single- and double-column Track 5 paper figures."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data/track5_median.csv"
DEFAULT_PROFILE_CSV = ROOT / "data/quant_profile.csv"
DOUBLE_COLUMN_WIDTH = 7.0
SINGLE_COLUMN_WIDTH = (DOUBLE_COLUMN_WIDTH - 0.375) / 2.0

MODELS = ("Qwen3-VL-4B", "Qwen3-VL-8B", "Qwen3-VL-32B")
MODEL_LABELS = ("4B", "8B", "32B")
M_VALUES = (711, 1024, 2048, 4096)
COMPOSITION_M_VALUES = (711, 4096)

PATHS = (
    ("W8 MBQ-QIG", "mbq_qig_e2e_ms"),
    ("W8 MASQuant-Split", "masquant_e2e_ms"),
    ("W8 MASQuant-CMC", "masquant_cmc_e2e_ms"),
    ("W8 MQuant", "mquant_e2e_ms"),
    ("W4 MBQ-QIG", "mbq_qig_w4a8_qqq_e2e_ms"),
    ("W4 MASQuant-Split", "masquant_w4a8_qqq_e2e_ms"),
    ("W4 MASQuant-CMC", "masquant_cmc_w4a8_qqq_e2e_ms"),
    ("W4 MQuant", "mquant_w4a8_qqq_e2e_ms"),
)

STAGE_COLORS = {
    "Quant": "#56B4E9",
    "Smoothing": "#009E73",
    "Hadamard": "#CC79A7",
    "GEMM": "#0072B2",
    "CMC": "#E69F00",
    "Output": "#8A8A8A",
    "Padding": "#BDBDBD",
    "Power2": "#9ECAE1",
    "Group-mix": "#3182BD",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--profile-csv", type=Path, default=DEFAULT_PROFILE_CSV
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for generated PNG and PDF files",
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 96:
        raise ValueError(f"expected 96 median rows, found {len(rows)}")
    return rows


def value(row: dict[str, str], key: str) -> float:
    raw = row.get(key, "")
    return float(raw) if raw else 0.0


def selected(
    rows: list[dict[str, str]], model: str, m: int, linear_type: str | None = None
) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row["model"] == model
        and int(row["M"]) == m
        and (linear_type is None or row["linear_type"] == linear_type)
    ]


def aggregate_speedup(
    rows: list[dict[str, str]], model: str, m: int, e2e_field: str
) -> float:
    subset = selected(rows, model, m)
    bf16 = sum(value(row, "bf16_ms") for row in subset)
    quantized = sum(value(row, e2e_field) for row in subset)
    return bf16 / quantized


def configure_style() -> None:
    mpl.rcParams.update(
        {
            # Times New Roman is not installed on the current host. Liberation
            # Serif is metrically compatible and preserves the intended style.
            "font.family": "Liberation Serif",
            "mathtext.fontset": "stix",
            # The figure is exported at its intended two-column paper width
            # (about 7.1 in), so these are also the effective print sizes.
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#333333",
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 7.3,
            "figure.dpi": 160,
            "savefig.dpi": 400,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw_panel_labels(figure: mpl.figure.Figure) -> None:
    """Place panel markers on a shared figure-level alignment grid."""
    for x, y, label in (
        (0.010, 0.940, "(a)"),
        (0.550, 0.940, "(b)"),
        (0.010, 0.465, "(c)"),
        (0.550, 0.465, "(d)"),
    ):
        figure.text(
            x,
            y,
            label,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
        )


def draw_speedup_heatmap(axis: mpl.axes.Axes, rows: list[dict[str, str]]) -> None:
    matrix = np.array(
        [
            [
                aggregate_speedup(rows, "Qwen3-VL-8B", m, field)
                for m in M_VALUES
            ]
            for _, field in PATHS
        ]
    )
    norm = TwoSlopeNorm(vmin=0.30, vcenter=1.0, vmax=1.85)
    image = axis.imshow(matrix, aspect="auto", cmap="RdBu", norm=norm)
    axis.set_yticks(range(len(PATHS)), [name for name, _ in PATHS])
    axis.set_xticks(range(len(M_VALUES)), [str(m) for m in M_VALUES])
    axis.set_xlabel("Prefill tokens (M)")
    axis.tick_params(length=0)
    for boundary in (3.5,):
        axis.axhline(boundary, color="white", linewidth=2.0)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            speedup = matrix[row_index, column_index]
            rgba = image.cmap(image.norm(speedup))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            axis.text(
                column_index,
                row_index,
                f"{speedup:.2f}$\\times$",
                ha="center",
                va="center",
                color="white" if luminance < 0.52 else "#202020",
                fontsize=7.1,
            )
    colorbar = axis.figure.colorbar(
        image, ax=axis, fraction=0.020, pad=0.020, aspect=32
    )
    colorbar.outline.set_linewidth(0.55)
    colorbar.set_label("Speedup vs. BF16")
    colorbar.ax.tick_params(labelsize=7.0)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color("#333333")


def stage_specifications() -> tuple[tuple[str, str, dict[str, str]], ...]:
    return (
        (
            "MBQ-QIG",
            "mbq_qig_e2e_ms",
            {
                "Quant": "mbq_qig_breakdown_quant_ms",
                "GEMM": "mbq_qig_breakdown_gemm_ms",
            },
        ),
        (
            "MASQuant",
            "masquant_e2e_ms",
            {
                "Smoothing": "masquant_breakdown_transform_ms",
                "Quant": "masquant_breakdown_quant_ms",
                "GEMM": "masquant_breakdown_gemm_ms",
                "Output": "masquant_breakdown_output_ms",
            },
        ),
        (
            "MASQuant+CMC",
            "masquant_cmc_e2e_ms",
            {
                "Smoothing": "masquant_cmc_breakdown_transform_ms",
                "Quant": "masquant_cmc_breakdown_quant_ms",
                "GEMM": "masquant_cmc_breakdown_gemm_ms",
                "CMC": "masquant_cmc_breakdown_cmc_ms",
                "Output": "masquant_cmc_breakdown_output_ms",
            },
        ),
        (
            "MQuant",
            "mquant_e2e_ms",
            {
                "Hadamard": "mquant_breakdown_transform_ms",
                "Quant": "mquant_breakdown_quant_ms",
                "GEMM": "mquant_breakdown_gemm_ms",
            },
        ),
    )


def draw_composition(axis: mpl.axes.Axes, rows: list[dict[str, str]]) -> None:
    specs = stage_specifications()
    stages = ("Smoothing", "Hadamard", "Quant", "GEMM", "CMC", "Output")
    x_positions: list[float] = []
    group_centers: list[float] = []
    labels: list[str] = []
    compositions: list[dict[str, float]] = []
    for path_index, (path_name, e2e_field, fields) in enumerate(specs):
        base = path_index * 3.5
        group_centers.append(base + 0.725)
        for m_index, m in enumerate(COMPOSITION_M_VALUES):
            subset = selected(rows, "Qwen3-VL-8B", m)
            x_positions.append(base + m_index * 1.45)
            labels.append(str(m))
            total = sum(value(row, e2e_field) for row in subset)
            compositions.append(
                {
                    stage: 100.0
                    * sum(value(row, fields.get(stage, "")) for row in subset)
                    / total
                    if stage in fields
                    else 0.0
                    for stage in stages
                }
            )

    bottoms = np.zeros(len(x_positions))
    for stage in stages:
        heights = np.array([composition[stage] for composition in compositions])
        axis.bar(
            x_positions,
            heights,
            width=0.68,
            bottom=bottoms,
            color=STAGE_COLORS[stage],
            edgecolor="white",
            linewidth=0.35,
            label=stage,
        )
        bottoms += heights
    axis.set_ylim(0, 100)
    axis.set_ylabel("Full-path latency share (%)")
    axis.set_xticks(x_positions, labels, rotation=28, ha="right")
    axis.tick_params(axis="x", labelsize=6.8)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.8)
    axis.set_axisbelow(True)
    group_labels = ("MBQ-QIG", "MASQuant\nSplit", "MASQuant\nCMC", "MQuant")
    for center, path_label in zip(group_centers, group_labels):
        axis.text(center, -19.0, path_label, ha="center", va="top", fontsize=7.0, linespacing=0.9)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.29),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.3,
    )


def draw_hadamard_shape(axis: mpl.axes.Axes, rows: list[dict[str, str]]) -> None:
    stages = (
        ("Padding", "mquant_hadamard_pad_ms"),
        ("Power2", "mquant_hadamard_power2_ms"),
        ("Group-mix", "mquant_hadamard_mix_ms"),
    )
    x_positions = np.arange(len(MODELS))
    labels = (
        "4B\n156$\\times$\n64",
        "8B\n12$\\times$\n1024",
        "32B\n52$\\times$\n512",
    )
    stage_values = {stage: [] for stage, _ in stages}
    for model in MODELS:
        row = selected(rows, model, 4096, "down_proj")[0]
        for stage, field in stages:
            stage_values[stage].append(value(row, field))

    bottoms = np.zeros(len(x_positions))
    for stage, _ in stages:
        heights = np.array(stage_values[stage])
        axis.bar(
            x_positions,
            heights,
            width=0.78,
            bottom=bottoms,
            color=STAGE_COLORS[stage],
            edgecolor="white",
            linewidth=0.35,
            label=stage,
        )
        bottoms += heights
    axis.set_ylabel("Hadamard latency (ms)")
    axis.set_xticks(x_positions, labels)
    axis.tick_params(axis="x", labelsize=6.8)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.8)
    axis.set_axisbelow(True)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.60, 1.04),
        ncol=3,
        frameon=False,
        columnspacing=0.45,
        handlelength=0.80,
        handletextpad=0.32,
        fontsize=7.5,
    )


def draw_cmc_shape(axis: mpl.axes.Axes, rows: list[dict[str, str]]) -> None:
    linear_types = ("qkv_proj", "o_proj", "gateup", "down_proj")
    labels = ("QKV", "O", "Gate/Up", "Down")
    x = np.arange(len(linear_types))
    width = 0.34
    colors = ("#FDD49E", "#D95F0E")
    for offset, m, color in zip((-width / 2, width / 2), (711, 4096), colors):
        values = [
            value(selected(rows, "Qwen3-VL-8B", m, linear_type)[0], "masquant_cmc_isolated_ms")
            for linear_type in linear_types
        ]
        axis.bar(
            x + offset,
            values,
            width,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            label=f"M={m}",
        )
    axis.set_ylabel("CMC latency (ms)")
    axis.set_xticks(x, labels, rotation=30, ha="right")
    axis.tick_params(axis="x", labelsize=6.8, pad=3.0)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.8)
    axis.set_axisbelow(True)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.65,
        handlelength=0.80,
        handletextpad=0.32,
    )


def read_quant_profile(path: Path) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = ("Latency", "Instructions", "Compute SOL", "DRAM SOL")
    if tuple(row["metric"] for row in rows) != expected:
        raise ValueError(f"unexpected quantization profile schema in {path}")
    dynamic = np.array([float(row["dynamic"]) for row in rows])
    static = np.array([float(row["static"]) for row in rows])
    return expected, dynamic, static


def draw_quant_profile(axis: mpl.axes.Axes, profile_path: Path) -> None:
    metrics, dynamic, static = read_quant_profile(profile_path)
    dynamic_relative = dynamic / static
    static_relative = np.ones_like(dynamic_relative)
    x = np.arange(len(metrics))
    width = 0.34
    axis.bar(
        x - width / 2,
        dynamic_relative,
        width,
        color="#D55E00",
        edgecolor="white",
        linewidth=0.4,
        label="Per-token dynamic",
    )
    axis.bar(
        x + width / 2,
        static_relative,
        width,
        color="#0072B2",
        edgecolor="white",
        linewidth=0.4,
        label="Per-tensor static",
    )
    axis.axhline(1.0, color="#555555", linewidth=0.75, linestyle="--")
    axis.set_ylim(0.75, 1.28)
    axis.set_ylabel("Normalized to static")
    axis.set_xticks(x, metrics, rotation=22, ha="right")
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.8)
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", bbox_to_anchor=(1.0, 1.06), frameon=False)


def save_exact(figure: mpl.figure.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{stem}.png", facecolor="white")
    figure.savefig(output_dir / f"{stem}.pdf", facecolor="white")
    plt.close(figure)


def label_panel(figure: mpl.figure.Figure, x: float, label: str) -> None:
    figure.text(
        x, 0.985, label, fontsize=9.0, fontweight="bold", ha="left", va="top"
    )


def resize_bars(axis: mpl.axes.Axes, width: float) -> None:
    for patch in axis.patches:
        center = patch.get_x() + patch.get_width() / 2.0
        patch.set_width(width)
        patch.set_x(center - width / 2.0)


def draw_heatmap_figure(rows: list[dict[str, str]], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.72))
    figure.subplots_adjust(left=0.39, right=0.80, bottom=0.17, top=0.93)
    draw_speedup_heatmap(axis, rows)

    axis.set_yticklabels([])
    for row, (name, _) in enumerate(PATHS):
        axis.text(
            -0.53,
            row,
            name,
            transform=axis.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=8.0,
            clip_on=False,
        )
    for item in axis.texts:
        item.set_fontsize(8.0)
    axis.tick_params(axis="x", labelsize=8.0)
    axis.xaxis.label.set_fontsize(8.3)

    heatmap_box = axis.get_position()
    colorbar_axis = figure.axes[-1]
    colorbar_axis.set_position([0.830, heatmap_box.y0, 0.024, heatmap_box.height])
    colorbar_axis.tick_params(labelsize=8.0)
    colorbar_axis.yaxis.label.set_fontsize(8.3)
    save_exact(figure, output_dir, "track5_speedup_heatmap")


def draw_breakdown_figure(
    rows: list[dict[str, str]], profile_path: Path, output_dir: Path
) -> None:
    figure = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 2.40))
    grid = figure.add_gridspec(
        1,
        3,
        left=0.070,
        right=0.992,
        bottom=0.310,
        top=0.735,
        width_ratios=(1.0, 1.0, 1.0),
        wspace=0.50,
    )
    composition_axis = figure.add_subplot(grid[0, 0])
    shape_grid = grid[0, 1].subgridspec(
        1, 2, width_ratios=(1.0, 1.0), wspace=0.58
    )
    hadamard_axis = figure.add_subplot(shape_grid[0, 0])
    cmc_axis = figure.add_subplot(shape_grid[0, 1])
    profile_axis = figure.add_subplot(grid[0, 2])

    draw_composition(composition_axis, rows)
    draw_hadamard_shape(hadamard_axis, rows)
    draw_cmc_shape(cmc_axis, rows)
    draw_quant_profile(profile_axis, profile_path)

    resize_bars(composition_axis, 0.80)
    resize_bars(hadamard_axis, 0.48)
    resize_bars(cmc_axis, 0.52)
    resize_bars(profile_axis, 0.25)

    for item, label in zip(
        composition_axis.texts,
        ("MBQ-\nQIG", "MAS-\nQuant\nSplit", "MAS-\nQuant\nCMC", "MQuant"),
    ):
        item.set_text(label)
        item.set_fontsize(8.0)
        item.set_y(-34.0)
        item.set_linespacing(0.82)

    composition_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=0.65,
        handlelength=0.85,
        handletextpad=0.30,
        fontsize=7.6,
    )
    hadamard_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=1,
        frameon=False,
        labelspacing=0.12,
        handlelength=0.62,
        handletextpad=0.20,
        fontsize=7.6,
    )
    cmc_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=1,
        frameon=False,
        labelspacing=0.12,
        handlelength=0.62,
        handletextpad=0.22,
        fontsize=7.6,
    )
    profile_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        columnspacing=0.45,
        handlelength=0.65,
        handletextpad=0.24,
        fontsize=7.6,
    )

    for axis in (composition_axis, hadamard_axis, cmc_axis, profile_axis):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(axis="both", labelsize=8.0)
        axis.xaxis.label.set_fontsize(8.3)
        axis.yaxis.label.set_fontsize(8.3)
    for tick in composition_axis.get_xticklabels():
        tick.set_rotation(68)
        tick.set_horizontalalignment("right")
        tick.set_rotation_mode("anchor")
    hadamard_axis.set_xticks(
        range(3),
        ("4B", "8B", "32B"),
        rotation=30,
        ha="right",
        rotation_mode="anchor",
    )
    for tick in hadamard_axis.get_xticklabels():
        tick.set_fontsize(8.0)
        tick.set_linespacing(0.82)
    for tick in cmc_axis.get_xticklabels():
        tick.set_rotation(55)
        tick.set_horizontalalignment("right")
        tick.set_rotation_mode("anchor")

    label_panel(figure, 0.012, "(a)")
    label_panel(figure, 0.365, "(b)")
    label_panel(figure, 0.718, "(c)")
    save_exact(figure, output_dir, "track5_efficiency_breakdown")


def main() -> None:
    args = parse_args()
    rows = read_rows(args.csv)
    configure_style()
    mpl.rcParams.update(
        {
            "font.family": "Nimbus Roman",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "savefig.dpi": 400,
        }
    )
    draw_heatmap_figure(rows, args.output_dir)
    draw_breakdown_figure(rows, args.profile_csv, args.output_dir)


if __name__ == "__main__":
    main()
