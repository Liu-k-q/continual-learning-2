from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("outputs/embodied_ego_e3_allseeds")
OUT = Path("outputs/embodied_ego_p0_analysis")


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def fmt(values: list[float], decimals: int = 2) -> str:
    mean, std = mean_std(values)
    return f"{mean:.{decimals}f}\\pm{std:.{decimals}f}"


def load_facade(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["results"]["facade"]


def task_sets_from_records(records: list[dict], num_tasks: int) -> dict[str, set[int]]:
    by_atom: dict[str, set[int]] = defaultdict(set)
    for record in records:
        atom_id = str(record["shared_component_id"])
        task_id = int(record["task_id"])
        by_atom[atom_id].add(task_id)

    return {atom_id: {t for t in tasks if 0 <= t < num_tasks} for atom_id, tasks in by_atom.items()}


def build_pair_matrix(records: list[dict], num_tasks: int) -> np.ndarray:
    matrix = np.zeros((num_tasks, num_tasks), dtype=int)
    for tasks in task_sets_from_records(records, num_tasks).values():
        task_list = sorted(tasks)
        for i in task_list:
            matrix[i, i] += 1
        for i, src in enumerate(task_list):
            for dst in task_list[i + 1 :]:
                matrix[src, dst] += 1
                matrix[dst, src] += 1
    return matrix


def save_heatmap(matrix: np.ndarray, out_png: Path, out_pdf: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    im = ax.imshow(matrix, cmap="YlGnBu", interpolation="nearest")
    ax.set_xlabel("Task ID")
    ax.set_ylabel("Task ID")
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    ax.set_title("Embodied-Ego Shared Atom Alignment Co-occurrence")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            if value:
                ax.text(col, row, str(value), ha="center", va="center", fontsize=7)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("# shared atoms")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(ROOT.glob("seed*_facade.json"))
    if not paths:
        raise FileNotFoundError(f"No seed*_facade.json found in {ROOT}")

    rows: list[dict[str, float | int]] = []
    matrices: list[np.ndarray] = []
    for path in paths:
        seed = int(path.stem.split("_")[0].replace("seed", ""))
        result = load_facade(path)
        summary = result["mechanism_summary"]
        promotions = len(result.get("promotion_records", []))
        alignments = len(result.get("alignment_records", []))
        rows.append(
            {
                "seed": seed,
                "avg_acc": 100.0 * float(result["average_accuracy"]),
                "shared": int(result["shared_components"]),
                "private": int(result["private_components"]),
                "candidate": int(result.get("candidate_components", 0)),
                "promotions": promotions,
                "alignments": alignments,
                "usage_mean": float(summary["shared_usage_mean"]),
                "usage_max": int(summary["shared_usage_max"]),
                "inf_comps": int(summary["inference_components_total"]),
                "ratio": float(summary["memory_ratio_vs_independent_inference"]),
            }
        )
        matrices.append(build_pair_matrix(result.get("alignment_records", []), num_tasks=10))

    fieldnames = list(rows[0].keys())
    with (OUT / "embodied_ego_mechanism_by_seed.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_fields = [name for name in fieldnames if name != "seed"]
    summary_row = {"metric": "Embodied-Ego 10T"}
    for name in summary_fields:
        decimals = 3 if name == "ratio" else 2
        summary_row[name] = fmt([float(row[name]) for row in rows], decimals=decimals)
    with (OUT / "embodied_ego_mechanism_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", *summary_fields])
        writer.writeheader()
        writer.writerow(summary_row)

    latex = (
        "\\begin{table}[!t]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption{Embodied-Ego 10T 上的 FACADE 共享机制统计。}\n"
        "\\label{tab:embodied_mechanism_cn}\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        "数据集 & Shared & Private & Promotions & Alignments & Usage Mean & Usage Max & Ratio \\\\\n"
        "\\midrule\n"
        f"Embodied-Ego 10T & ${summary_row['shared']}$ & ${summary_row['private']}$ & ${summary_row['promotions']}$ & ${summary_row['alignments']}$ & ${summary_row['usage_mean']}$ & ${summary_row['usage_max']}$ & ${summary_row['ratio']}$ \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    (OUT / "embodied_ego_mechanism_table.tex").write_text(latex, encoding="utf-8")

    mean_matrix = np.rint(np.mean(np.stack(matrices, axis=0), axis=0)).astype(int)
    np.savetxt(OUT / "embodied_ego_task_pair_shared_matrix.csv", mean_matrix, delimiter=",", fmt="%d")
    save_heatmap(
        mean_matrix,
        OUT / "embodied_ego_task_pair_shared_matrix.png",
        OUT / "embodied_ego_task_pair_shared_matrix.pdf",
    )

    print("wrote", OUT)
    print("mechanism summary:", summary_row)
    print("matrix total off-diagonal:", int((mean_matrix.sum() - np.trace(mean_matrix)) / 2))


if __name__ == "__main__":
    main()
