"""Create compact threshold sensitivity figures for the main paper."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


LABELS = {
    "cifar100_20t": "CIFAR-100 20T",
    "cifar100": "CIFAR-100 20T",
    "imagenet_r_10t": "ImageNet-R 10T",
    "imagenet_r_20t": "ImageNet-R 20T",
    "imagenet_r_40t": "ImageNet-R 40T",
    "imagenet_r": "ImageNet-R 40T",
}

ORDER = ("cifar100_20t", "imagenet_r_10t", "imagenet_r_20t", "imagenet_r_40t")


def normalized_label(row: dict[str, str]) -> str:
    if row.get("dataset_label"):
        return row["dataset_label"]
    if row["dataset"] == "cifar100":
        return "cifar100_20t"
    if row["dataset"] == "imagenet_r":
        return "imagenet_r_40t"
    return row["dataset"]


def load_rows(paths: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str, float]] = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                label = normalized_label(row)
                key = (label, row["sweep"], float(row["threshold"]))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "dataset_label": label,
                        "sweep": row["sweep"],
                        "threshold": float(row["threshold"]),
                        "avg_acc": 100.0 * float(row["avg_acc"]),
                        "memory_ratio": float(row["memory_ratio"]),
                    }
                )
    return rows


def selected_rows(rows: list[dict[str, object]], label: str, sweep: str) -> list[dict[str, object]]:
    selected = [row for row in rows if row["dataset_label"] == label and row["sweep"] == sweep]
    return sorted(selected, key=lambda row: row["threshold"])


def plot_compact(
    rows: list[dict[str, object]],
    metric: str,
    ylabel: str,
    output_path: Path,
    legend_kwargs: dict[str, object] | None = None,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(3.55, 1.85), sharey=True)
    sweeps = (
        ("tau_sh", r"$\tau_{\mathrm{sh}}$"),
        ("tau_cand", r"$\tau_{\mathrm{cand}}$"),
    )
    colors = ("#4c78a8", "#f58518", "#54a24b", "#b279a2")
    markers = ("o", "s", "^", "D")

    for axis, (sweep, xlabel) in zip(axes, sweeps):
        for label, color, marker in zip(ORDER, colors, markers):
            data = selected_rows(rows, label, sweep)
            if not data:
                continue
            axis.plot(
                [row["threshold"] for row in data],
                [row[metric] for row in data],
                marker=marker,
                markersize=2.6,
                linewidth=1.0,
                color=color,
                label=LABELS[label],
            )
        axis.axvline(0.7, color="0.45", linestyle="--", linewidth=0.8)
        axis.set_xlabel(xlabel, labelpad=1)
        axis.grid(True, linestyle=":", linewidth=0.5)
        axis.tick_params(axis="both", length=2, pad=1)
    axes[0].set_ylabel(ylabel, labelpad=2)
    if legend_kwargs is not None:
        axes[1].legend(
            frameon=False,
            handlelength=1.0,
            borderpad=0.1,
            labelspacing=0.2,
            **legend_kwargs,
        )
    fig.tight_layout(pad=0.2, w_pad=0.5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def plot_legend(output_path: Path) -> None:
    """Standalone horizontal legend shared by both compact panels."""
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.55, 0.32))
    colors = ("#4c78a8", "#f58518", "#54a24b", "#b279a2")
    markers = ("o", "s", "^", "D")
    for label, color, marker in zip(ORDER, colors, markers):
        ax.plot(
            [],
            [],
            marker=marker,
            markersize=3.0,
            linewidth=1.0,
            color=color,
            label=LABELS[label],
        )
    ax.legend(
        frameon=False,
        loc="center",
        ncol=4,
        handlelength=1.0,
        borderpad=0.1,
        labelspacing=0.2,
        columnspacing=1.2,
    )
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot compact threshold sweep figures")
    parser.add_argument(
        "--summaries",
        type=Path,
        nargs="+",
        default=[Path("outputs/threshold_sweep_fast_e3/summary.csv")],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/threshold_sweep_fast_e3/combined_figures"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.summaries)
    plot_compact(rows, "avg_acc", "Avg Acc (%)", args.output_dir / "threshold_acc_compact")
    plot_compact(rows, "memory_ratio", "Memory ratio", args.output_dir / "threshold_memory_compact")
    plot_legend(args.output_dir / "threshold_legend")
    print(f"Saved compact threshold figures to {args.output_dir}")


if __name__ == "__main__":
    main()
