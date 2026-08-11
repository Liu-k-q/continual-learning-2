"""Plot combined threshold sensitivity curves for four datasets."""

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
    dataset = row["dataset"]
    if dataset == "cifar100":
        return "cifar100_20t"
    if dataset == "imagenet_r":
        return "imagenet_r_40t"
    return dataset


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
                        "avg_acc": float(row["avg_acc"]),
                        "memory_ratio": float(row["memory_ratio"]),
                    }
                )
    return rows


def selected_rows(rows: list[dict[str, object]], label: str, sweep: str) -> list[dict[str, object]]:
    selected = [
        row for row in rows if row["dataset_label"] == label and row["sweep"] == sweep
    ]
    return sorted(selected, key=lambda row: row["threshold"])


def plot_metric(
    rows: list[dict[str, object]],
    metric: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    sweeps = (("tau_sh", r"Sweep $\tau_{\mathrm{sh}}$"), ("tau_cand", r"Sweep $\tau_{\mathrm{cand}}$"))

    for axis, (sweep, title) in zip(axes, sweeps):
        for label in ORDER:
            data = selected_rows(rows, label, sweep)
            if not data:
                continue
            x_values = [row["threshold"] for row in data]
            y_values = [row[metric] for row in data]
            if metric == "avg_acc":
                y_values = [100.0 * value for value in y_values]
            axis.plot(x_values, y_values, marker="o", linewidth=1.8, label=LABELS[label])
        axis.axvline(0.7, color="0.45", linestyle="--", linewidth=1.0)
        axis.set_title(title)
        axis.set_xlabel("Threshold")
        axis.grid(True, linestyle=":", linewidth=0.7)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_single_sweep(
    rows: list[dict[str, object]],
    metric: str,
    ylabel: str,
    sweep: str,
    title: str,
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(3.8, 2.8))
    for label in ORDER:
        data = selected_rows(rows, label, sweep)
        if not data:
            continue
        x_values = [row["threshold"] for row in data]
        y_values = [row[metric] for row in data]
        if metric == "avg_acc":
            y_values = [100.0 * value for value in y_values]
        axis.plot(x_values, y_values, marker="o", linewidth=1.8, label=LABELS[label])

    axis.axvline(0.7, color="0.45", linestyle="--", linewidth=1.0)
    axis.set_title(title)
    axis.set_xlabel("Threshold")
    axis.set_ylabel(ylabel)
    axis.grid(True, linestyle=":", linewidth=0.7)
    axis.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def write_merged(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["dataset_label", "sweep", "threshold", "avg_acc", "memory_ratio"],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot combined threshold sweep curves")
    parser.add_argument(
        "--summaries",
        type=Path,
        nargs="+",
        default=[
            Path("outputs/threshold_sweep_fast/summary.csv"),
            Path("outputs/threshold_sweep_fast/summary_imagenet_10t_20t.csv"),
        ],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threshold_sweep_fast/combined_figures"))
    parser.add_argument("--merged", type=Path, default=Path("outputs/threshold_sweep_fast/summary_four_datasets.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.summaries)
    write_merged(rows, args.merged)
    plot_metric(rows, "avg_acc", "Avg Acc (%)", args.output_dir / "threshold_acc")
    plot_metric(rows, "memory_ratio", "Inference Memory Ratio", args.output_dir / "threshold_memory_ratio")
    plot_single_sweep(
        rows,
        "avg_acc",
        "Avg Acc (%)",
        "tau_sh",
        r"Accuracy: Sweep $\tau_{\mathrm{sh}}$",
        args.output_dir / "threshold_acc_tau_sh",
    )
    plot_single_sweep(
        rows,
        "avg_acc",
        "Avg Acc (%)",
        "tau_cand",
        r"Accuracy: Sweep $\tau_{\mathrm{cand}}$",
        args.output_dir / "threshold_acc_tau_cand",
    )
    plot_single_sweep(
        rows,
        "memory_ratio",
        "Inference Memory Ratio",
        "tau_sh",
        r"Memory: Sweep $\tau_{\mathrm{sh}}$",
        args.output_dir / "threshold_memory_tau_sh",
    )
    plot_single_sweep(
        rows,
        "memory_ratio",
        "Inference Memory Ratio",
        "tau_cand",
        r"Memory: Sweep $\tau_{\mathrm{cand}}$",
        args.output_dir / "threshold_memory_tau_cand",
    )
    print(f"Saved merged summary to {args.merged}")
    print(f"Saved figures to {args.output_dir}")


if __name__ == "__main__":
    main()
