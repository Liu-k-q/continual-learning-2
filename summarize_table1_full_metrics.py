"""Aggregate the Table 1 re-runs into ACC / Precision / Recall / F1 (mean +/- std).

Also diffs the recomputed accuracy against the published Table 1 so any
divergence from the original run is caught instead of silently shipped.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
from pathlib import Path

RESULT_DIR = Path(os.environ.get("TABLE1_OUT", "outputs/table1_full_metrics"))
SEEDS = [0, 1, 2]

DATASETS = [
    ("cifar100_20t", "CIFAR-100 20T", 20),
    ("imagenet_r_10t", "ImageNet-R 10T", 10),
    ("imagenet_r_20t", "ImageNet-R 20T", 20),
    ("imagenet_r_40t", "ImageNet-R 40T", 40),
]

METHODS = [
    ("linear_probe", "Linear Probe"),
    ("baseline_a", "Independent LoRA"),
    ("dual_lora", "DualLoRA"),
    ("inflora", "InfLoRA"),
    ("facade", "FACADE"),
]

# components of a rank-4 LoRA on ViT-B/16 Q+V: 12 blocks * 2 proj * 2 * 4
COMPONENTS_PER_TASK = 96

# published Table 1 accuracy, used purely as a regression check
PUBLISHED_ACC = {
    ("cifar100_20t", "linear_probe"): 87.38,
    ("cifar100_20t", "baseline_a"): 89.45,
    ("cifar100_20t", "dual_lora"): 87.57,
    ("cifar100_20t", "inflora"): 89.37,
    ("cifar100_20t", "facade"): 89.23,
    ("imagenet_r_10t", "linear_probe"): 54.88,
    ("imagenet_r_10t", "baseline_a"): 63.53,
    ("imagenet_r_10t", "dual_lora"): 59.72,
    ("imagenet_r_10t", "inflora"): 63.84,
    ("imagenet_r_10t", "facade"): 63.40,
    ("imagenet_r_20t", "linear_probe"): 56.90,
    ("imagenet_r_20t", "baseline_a"): 59.65,
    ("imagenet_r_20t", "dual_lora"): 60.47,
    ("imagenet_r_20t", "inflora"): 62.57,
    ("imagenet_r_20t", "facade"): 59.69,
    ("imagenet_r_40t", "linear_probe"): 62.42,
    ("imagenet_r_40t", "baseline_a"): 64.41,
    ("imagenet_r_40t", "dual_lora"): 67.10,
    ("imagenet_r_40t", "inflora"): 65.65,
    ("imagenet_r_40t", "facade"): 63.58,
}

METRIC_KEYS = [
    ("average_accuracy", "ACC"),
    ("average_precision", "Precision"),
    ("average_recall", "Recall"),
    ("average_f1", "F1"),
]


def mean_std(values):
    if not values:
        return math.nan, math.nan
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def fmt(mean, std, digits=2):
    if math.isnan(mean):
        return "--"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def main() -> None:
    rows = []
    missing = []
    regressions = []

    for ds_key, ds_label, num_tasks in DATASETS:
        independent_components = num_tasks * COMPONENTS_PER_TASK

        for method_key, method_label in METHODS:
            per_metric = {key: [] for key, _ in METRIC_KEYS}
            components = []

            for seed in SEEDS:
                # new layout: one result.json per (dataset, seed, method)
                path = RESULT_DIR / f"{ds_key}_seed{seed}_{method_key}" / "result.json"
                if not path.exists():
                    missing.append(f"{ds_key}_seed{seed}_{method_key}")
                    continue
                try:
                    results = json.load(open(path, encoding="utf-8"))["results"]
                except Exception as exc:  # noqa: BLE001
                    missing.append(f"{ds_key}_seed{seed}_{method_key}: load error {exc}")
                    continue
                if method_key not in results:
                    missing.append(f"{ds_key}_seed{seed}_{method_key}: missing {method_key}")
                    continue
                entry = results[method_key]
                for key, _ in METRIC_KEYS:
                    per_metric[key].append(entry[key] * 100.0)
                components.append(
                    entry["shared_components"] + entry["private_components"]
                )

            stats = {key: mean_std(per_metric[key]) for key, _ in METRIC_KEYS}
            comp_mean, comp_std = mean_std([float(c) for c in components])
            ratio_mean, ratio_std = mean_std(
                [c / independent_components for c in components]
            )

            acc_mean = stats["average_accuracy"][0]
            published = PUBLISHED_ACC.get((ds_key, method_key))
            if published is not None and not math.isnan(acc_mean):
                delta = acc_mean - published
                if abs(delta) > 0.005:
                    regressions.append(
                        f"{ds_label} / {method_label}: rerun {acc_mean:.2f} vs "
                        f"published {published:.2f} (delta {delta:+.2f})"
                    )

            rows.append(
                {
                    "dataset": ds_label,
                    "method": method_label,
                    "n_seeds": len(per_metric["average_accuracy"]),
                    "acc": stats["average_accuracy"],
                    "precision": stats["average_precision"],
                    "recall": stats["average_recall"],
                    "f1": stats["average_f1"],
                    "comps": (comp_mean, comp_std),
                    "ratio": (ratio_mean, ratio_std),
                    "published_acc": published,
                }
            )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- markdown ----
    lines = [
        "# Table 1 — full classification metrics",
        "",
        "Mean±std over seeds 0/1/2. All values in percent. Precision / Recall / F1 are",
        "macro-averaged within each task, then averaged over tasks with the same rule",
        "used for Avg Acc (final-row average of the task-incremental accuracy matrix).",
        "",
        "| Dataset | Method | ACC | Precision | Recall | F1 | Inf. comps | Ratio |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        comp_mean, comp_std = row["comps"]
        comp_txt = (
            "--" if math.isnan(comp_mean)
            else (f"{comp_mean:.0f}" if comp_std < 0.05 else f"{comp_mean:.0f}±{comp_std:.0f}")
        )
        ratio_mean, ratio_std = row["ratio"]
        ratio_txt = (
            "--" if math.isnan(ratio_mean)
            else (f"{ratio_mean:.3f}" if ratio_std < 0.0005 else f"{ratio_mean:.3f}±{ratio_std:.3f}")
        )
        lines.append(
            f"| {row['dataset']} | {row['method']} | {fmt(*row['acc'])} | "
            f"{fmt(*row['precision'])} | {fmt(*row['recall'])} | {fmt(*row['f1'])} | "
            f"{comp_txt} | {ratio_txt} |"
        )

    lines += ["", "## Reproducibility check against the published Table 1", ""]
    if regressions:
        lines.append("Accuracy differs from the published table:")
        lines += [f"- {item}" for item in regressions]
    else:
        lines.append("All accuracy values reproduce the published Table 1 exactly (delta < 0.005).")
    if missing:
        lines += ["", "Missing runs:"] + [f"- {item}" for item in sorted(set(missing))]

    md_path = RESULT_DIR / "table1_full_metrics.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- csv ----
    csv_path = RESULT_DIR / "table1_full_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "dataset", "method", "n_seeds",
            "acc_mean", "acc_std",
            "precision_mean", "precision_std",
            "recall_mean", "recall_std",
            "f1_mean", "f1_std",
            "inf_comps_mean", "inf_comps_std",
            "ratio_mean", "ratio_std",
            "published_acc",
        ])
        for row in rows:
            writer.writerow([
                row["dataset"], row["method"], row["n_seeds"],
                f"{row['acc'][0]:.4f}", f"{row['acc'][1]:.4f}",
                f"{row['precision'][0]:.4f}", f"{row['precision'][1]:.4f}",
                f"{row['recall'][0]:.4f}", f"{row['recall'][1]:.4f}",
                f"{row['f1'][0]:.4f}", f"{row['f1'][1]:.4f}",
                f"{row['comps'][0]:.1f}", f"{row['comps'][1]:.1f}",
                f"{row['ratio'][0]:.4f}", f"{row['ratio'][1]:.4f}",
                row["published_acc"],
            ])

    print("\n".join(lines))
    print(f"\nSaved: {md_path}\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
