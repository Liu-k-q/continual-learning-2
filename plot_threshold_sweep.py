"""Plot FACADE decoupled threshold sweep curves from summary.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_rows(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("threshold", "avg_acc", "inference_components", "memory_ratio"):
            row[key] = float(row[key])
    return rows


def rows_for(rows: list[dict[str, object]], dataset: str, sweep: str) -> list[dict[str, object]]:
    selected = [row for row in rows if row["dataset"] == dataset and row["sweep"] == sweep]
    return sorted(selected, key=lambda row: row["threshold"])


def plot_dataset(rows: list[dict[str, object]], dataset: str, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex="col")
    sweeps = (("tau_sh", r"$\tau_{\mathrm{sh}}$"), ("tau_cand", r"$\tau_{\mathrm{cand}}$"))

    for column, (sweep, label) in enumerate(sweeps):
        selected = rows_for(rows, dataset, sweep)
        thresholds = [row["threshold"] for row in selected]
        avg_acc = [100.0 * row["avg_acc"] for row in selected]
        components = [row["inference_components"] for row in selected]

        axes[0, column].plot(thresholds, avg_acc, marker="o", linewidth=1.8)
        axes[0, column].axvline(0.7, color="0.5", linestyle="--", linewidth=1.0)
        axes[0, column].set_title(f"Sweep {label}")
        axes[0, column].set_ylabel("Avg Acc (%)")
        axes[0, column].grid(True, linestyle=":", linewidth=0.7)

        axes[1, column].plot(thresholds, components, marker="o", linewidth=1.8, color="#b55239")
        axes[1, column].axvline(0.7, color="0.5", linestyle="--", linewidth=1.0)
        axes[1, column].set_xlabel(label)
        axes[1, column].set_ylabel("Inf. components")
        axes[1, column].grid(True, linestyle=":", linewidth=0.7)

    fig.suptitle(dataset.replace("_", "-").upper())
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{dataset}_threshold_sweep.png", dpi=300)
    fig.savefig(output_dir / f"{dataset}_threshold_sweep.pdf")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot threshold sweep curves")
    parser.add_argument("--summary", type=Path, default=Path("outputs/threshold_sweep/summary.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threshold_sweep/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.summary)
    datasets = sorted({str(row["dataset"]) for row in rows})
    for dataset in datasets:
        plot_dataset(rows, dataset, args.output_dir)
    print(f"Saved threshold sweep figures to {args.output_dir}")


if __name__ == "__main__":
    main()
