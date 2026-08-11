"""Plot FACADE 2D threshold-matrix heatmaps from a summary CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_matrix(summary_path: Path, metric: str) -> tuple[list[float], list[float], np.ndarray]:
    rows: list[dict[str, str]] = []
    with summary_path.open("r", encoding="utf-8") as file:
        rows.extend(csv.DictReader(file))
    tau_sh_values = sorted({float(row["tau_sh"]) for row in rows})
    tau_cand_values = sorted({float(row["tau_cand"]) for row in rows})
    by_point = {(float(row["tau_sh"]), float(row["tau_cand"])): row for row in rows}
    matrix = np.array(
        [
            [float(by_point[(tau_sh, tau_cand)][metric]) for tau_cand in tau_cand_values]
            for tau_sh in tau_sh_values
        ],
        dtype=float,
    )
    return tau_sh_values, tau_cand_values, matrix


def load_dataset_label(summary_path: Path) -> str:
    with summary_path.open("r", encoding="utf-8") as file:
        first_row = next(csv.DictReader(file))
    return first_row.get("dataset_label") or "threshold_matrix"


def annotate(axis: plt.Axes, matrix: np.ndarray, fmt: str, fontsize: float = 5.4) -> None:
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(col, row, fmt.format(matrix[row, col]), ha="center", va="center", fontsize=fontsize)


def plot(summary_path: Path, output_dir: Path) -> None:
    dataset_label = load_dataset_label(summary_path)
    tau_sh_values, tau_cand_values, acc = load_matrix(summary_path, "avg_acc")
    _, _, memory = load_matrix(summary_path, "memory_ratio")
    _, _, components = load_matrix(summary_path, "inference_components")
    acc_pct = 100.0 * acc

    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure, axes = plt.subplots(1, 3, figsize=(8.2, 2.8), constrained_layout=True)
    panels = (
        (acc_pct, "Avg Acc (%)", "YlGnBu", "{:.1f}"),
        (memory, "Inference Ratio", "YlOrRd", "{:.2f}"),
        (components, "Components", "PuBuGn", "{:.0f}"),
    )
    tick_labels = [f"{value:.1f}" for value in tau_cand_values]
    y_labels = [f"{value:.1f}" for value in tau_sh_values]

    for axis, (matrix, title, cmap, fmt) in zip(axes, panels):
        image = axis.imshow(matrix, origin="upper", cmap=cmap, aspect="auto")
        annotate(axis, matrix, fmt)
        axis.set_title(title)
        axis.set_xlabel(r"$\tau_{cand}$")
        axis.set_xticks(range(len(tick_labels)))
        axis.set_xticklabels(tick_labels, rotation=45, ha="right")
        axis.set_yticks(range(len(y_labels)))
        axis.set_yticklabels(y_labels)
        axis.tick_params(length=2, pad=1)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
    axes[0].set_ylabel(r"$\tau_{sh}$")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_base = output_dir / f"{dataset_label}_threshold_matrix_heatmap"
    figure.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot threshold matrix heatmaps")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot(args.summary, args.output_dir)
    print(f"Saved heatmaps to {args.output_dir}")


if __name__ == "__main__":
    main()
