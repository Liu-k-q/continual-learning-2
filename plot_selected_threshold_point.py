"""Plot selected FACADE threshold operating point.

This figure highlights the cross-threshold setting tau_sh=0.9 and
tau_cand=0.1 against nearby reference settings from the same fast protocol.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Point:
    dataset: str
    setting: str
    tau_sh: float
    tau_cand: float
    avg_acc: float
    memory_ratio: float


DATASET_LABELS = {
    "cifar100_20t": "CIFAR-100 20T",
    "imagenet_r_40t": "ImageNet-R 40T",
}

SELECTED_JSON = {
    "cifar100_20t": Path(
        "outputs/threshold_sweep_fast_hand2_boundary/cifar100_20t_tau_sh_0p9_tau_cand_0p1.json"
    ),
    "imagenet_r_40t": Path(
        "outputs/threshold_sweep_fast_hand2_boundary/imagenet_r_40t_tau_sh_0p9_tau_cand_0p1.json"
    ),
}

SUMMARY_PATH = Path("outputs/threshold_sweep_fast/summary.csv")
OUTPUT_DIR = Path("outputs/threshold_sweep_fast_hand2_boundary/selected_figures")


def normalized_dataset(row: dict[str, str]) -> str:
    if row.get("dataset_label"):
        return row["dataset_label"]
    if row["dataset"] == "cifar100":
        return "cifar100_20t"
    if row["dataset"] == "imagenet_r":
        return "imagenet_r_40t"
    return row["dataset"]


def load_summary_points() -> list[Point]:
    points: list[Point] = []
    seen: set[tuple[str, str]] = set()
    with SUMMARY_PATH.open("r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            dataset = normalized_dataset(row)
            tau_sh = float(row["tau_sh"])
            tau_cand = float(row["tau_cand"])
            setting = None
            if tau_sh == 0.7 and tau_cand == 0.7:
                setting = "0.7 / 0.7"
            elif tau_sh == 0.9 and tau_cand == 0.7:
                setting = "0.9 / 0.7"
            elif tau_sh == 0.7 and tau_cand == 0.1:
                setting = "0.7 / 0.1"
            if setting is None or dataset not in DATASET_LABELS:
                continue
            key = (dataset, setting)
            if key in seen:
                continue
            seen.add(key)
            points.append(
                Point(
                    dataset=dataset,
                    setting=setting,
                    tau_sh=tau_sh,
                    tau_cand=tau_cand,
                    avg_acc=float(row["avg_acc"]),
                    memory_ratio=float(row["memory_ratio"]),
                )
            )
    return points


def load_selected_points() -> list[Point]:
    points: list[Point] = []
    for dataset, path in SELECTED_JSON.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        result = data["results"]["facade"]
        mechanism = result["mechanism_summary"]
        config = data["config"]
        points.append(
            Point(
                dataset=dataset,
                setting="0.9 / 0.1",
                tau_sh=float(config["threshold"]),
                tau_cand=float(config["candidate_threshold"]),
                avg_acc=float(result["average_accuracy"]),
                memory_ratio=float(mechanism["memory_ratio_vs_independent_inference"]),
            )
        )
    return points


def write_selected_summary(points: list[Point], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["dataset", "setting", "tau_sh", "tau_cand", "avg_acc", "memory_ratio"],
        )
        writer.writeheader()
        for point in points:
            writer.writerow(point.__dict__)


def plot(points: list[Point], output_base: Path) -> None:
    styles = {
        "0.7 / 0.7": {"marker": "o", "color": "#4c78a8", "size": 48},
        "0.9 / 0.7": {"marker": "s", "color": "#72b7b2", "size": 52},
        "0.7 / 0.1": {"marker": "^", "color": "#f58518", "size": 58},
        "0.9 / 0.1": {"marker": "*", "color": "#d62728", "size": 150},
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=False, sharey=False)
    for axis, dataset in zip(axes, DATASET_LABELS):
        dataset_points = [point for point in points if point.dataset == dataset]
        for point in dataset_points:
            style = styles[point.setting]
            axis.scatter(
                point.memory_ratio,
                100.0 * point.avg_acc,
                s=style["size"],
                marker=style["marker"],
                color=style["color"],
                edgecolor="black" if point.setting == "0.9 / 0.1" else "white",
                linewidth=0.7,
                label=point.setting,
                zorder=3 if point.setting == "0.9 / 0.1" else 2,
            )
            axis.annotate(
                point.setting,
                (point.memory_ratio, 100.0 * point.avg_acc),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )
        axis.set_title(DATASET_LABELS[dataset])
        axis.set_xlabel("Inference memory ratio")
        axis.grid(True, linestyle=":", linewidth=0.7)
        x_values = [point.memory_ratio for point in dataset_points]
        y_values = [100.0 * point.avg_acc for point in dataset_points]
        axis.set_xlim(max(0.0, min(x_values) - 0.08), min(1.05, max(x_values) + 0.08))
        axis.set_ylim(min(y_values) - 0.8, max(y_values) + 0.8)
    axes[0].set_ylabel("Avg Acc (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), frameon=False, ncol=4, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    points = load_summary_points() + load_selected_points()
    write_selected_summary(points, OUTPUT_DIR / "selected_threshold_points.csv")
    plot(points, OUTPUT_DIR / "selected_threshold_operating_point")
    print(f"Saved selected threshold figure to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
