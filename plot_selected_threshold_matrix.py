"""Plot task-pair shared atom co-occurrence matrices for selected thresholds."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class MatrixRun:
    label: str
    title: str
    json_path: Path


RUNS = (
    MatrixRun(
        label="cifar100_20t",
        title="CIFAR-100 20T",
        json_path=Path(
            "outputs/threshold_sweep_fast_hand2_boundary/cifar100_20t_tau_sh_0p9_tau_cand_0p1.json"
        ),
    ),
    MatrixRun(
        label="imagenet_r_40t",
        title="ImageNet-R 40T",
        json_path=Path(
            "outputs/threshold_sweep_fast_hand2_boundary/imagenet_r_40t_tau_sh_0p9_tau_cand_0p1.json"
        ),
    ),
)

OUT = Path("outputs/threshold_sweep_fast_hand2_boundary/selected_matrices")


def task_sets_from_records(records: list[dict[str, object]], num_tasks: int) -> dict[str, set[int]]:
    by_atom: dict[str, set[int]] = defaultdict(set)
    for record in records:
        atom_id = str(record["shared_component_id"])
        task_id = int(record["task_id"])
        if 0 <= task_id < num_tasks:
            by_atom[atom_id].add(task_id)
    return by_atom


def build_pair_matrix(records: list[dict[str, object]], num_tasks: int) -> np.ndarray:
    matrix = np.zeros((num_tasks, num_tasks), dtype=int)
    for tasks in task_sets_from_records(records, num_tasks).values():
        task_list = sorted(tasks)
        for task in task_list:
            matrix[task, task] += 1
        for index, src in enumerate(task_list):
            for dst in task_list[index + 1 :]:
                matrix[src, dst] += 1
                matrix[dst, src] += 1
    return matrix


def save_matrix_csv(matrix: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(matrix.tolist())


def save_heatmap(matrix: np.ndarray, run: MatrixRun, output_base: Path) -> None:
    size = 4.8 if matrix.shape[0] <= 20 else 5.6
    fig, axis = plt.subplots(figsize=(size, size), constrained_layout=True)
    im = axis.imshow(matrix, cmap="YlGnBu", interpolation="nearest")
    axis.set_title(rf"{run.title}: $	au_{{sh}}=0.9, \tau_{{cand}}=0.1$")
    axis.set_xlabel("Task ID")
    axis.set_ylabel("Task ID")
    ticks = range(matrix.shape[0])
    if matrix.shape[0] <= 20:
        axis.set_xticks(ticks)
        axis.set_yticks(ticks)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = int(matrix[row, col])
                if value:
                    axis.text(col, row, str(value), ha="center", va="center", fontsize=5.8)
    else:
        major_ticks = list(range(0, matrix.shape[0], 5))
        axis.set_xticks(major_ticks)
        axis.set_yticks(major_ticks)
    cbar = fig.colorbar(im, ax=axis, shrink=0.82)
    cbar.set_label("# shared atom co-alignments")
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        data = json.loads(run.json_path.read_text(encoding="utf-8"))
        num_tasks = int(data["num_tasks"])
        records = data["results"]["facade"].get("alignment_records", [])
        matrix = build_pair_matrix(records, num_tasks)
        output_base = OUT / f"{run.label}_tau_sh_0p9_tau_cand_0p1_task_pair_matrix"
        save_matrix_csv(matrix, output_base.with_suffix(".csv"))
        save_heatmap(matrix, run, output_base)
        off_diag = int((matrix.sum() - np.trace(matrix)) / 2)
        print(
            f"{run.label}: tasks={num_tasks}, alignments={len(records)}, "
            f"off_diag_pair_count={off_diag}, output={output_base}"
        )


if __name__ == "__main__":
    main()
