"""Run a 2D FACADE threshold matrix with the fast sweep protocol.

This script keeps the protocol used by ``run_threshold_sweep_fast.py``: each
temporary LoRA is trained once, then multiple FACADE states are updated from the
same extracted components. Unlike the one-dimensional sensitivity sweep, this
version evaluates the full tau_sh x tau_cand grid.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import run_threshold_sweep_fast as fast


DEFAULT_THRESHOLDS = tuple(round(index / 10, 1) for index in range(11))


@dataclass(frozen=True)
class MatrixRunConfig:
    dataset: fast.DatasetConfig
    sweep: str
    threshold: float
    tau_sh: float
    tau_cand: float

    @property
    def key(self) -> str:
        sh = format_threshold(self.tau_sh)
        cand = format_threshold(self.tau_cand)
        return f"{self.dataset.label}_tau_sh_{sh}_tau_cand_{cand}"


def format_threshold(value: float) -> str:
    return f"{value:.1f}".replace(".", "p")


def build_matrix_runs(
    datasets: Sequence[fast.DatasetConfig],
    thresholds: Iterable[float],
) -> list[MatrixRunConfig]:
    values = [float(value) for value in thresholds]
    return [
        MatrixRunConfig(
            dataset=dataset,
            sweep="grid",
            threshold=tau_sh,
            tau_sh=tau_sh,
            tau_cand=tau_cand,
        )
        for dataset in datasets
        for tau_sh in values
        for tau_cand in values
    ]


def write_matrix_csv(
    rows: Sequence[dict[str, object]],
    tau_sh_values: Sequence[float],
    tau_cand_values: Sequence[float],
    metric: str,
    path: Path,
) -> None:
    by_point = {
        (float(row["tau_sh"]), float(row["tau_cand"])): row for row in rows
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["tau_sh\\tau_cand", *[f"{value:.1f}" for value in tau_cand_values]])
        for tau_sh in tau_sh_values:
            line = [f"{tau_sh:.1f}"]
            for tau_cand in tau_cand_values:
                value = by_point[(float(tau_sh), float(tau_cand))][metric]
                line.append(value)
            writer.writerow(line)


def write_dataset_matrices(rows: Sequence[dict[str, object]], output_dir: Path) -> None:
    by_dataset: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row["dataset_label"]), []).append(row)

    for dataset_label, dataset_rows in by_dataset.items():
        tau_sh_values = sorted({float(row["tau_sh"]) for row in dataset_rows})
        tau_cand_values = sorted({float(row["tau_cand"]) for row in dataset_rows})
        dataset_dir = output_dir / "matrices"
        write_matrix_csv(
            dataset_rows,
            tau_sh_values,
            tau_cand_values,
            "avg_acc",
            dataset_dir / f"{dataset_label}_accuracy.csv",
        )
        write_matrix_csv(
            dataset_rows,
            tau_sh_values,
            tau_cand_values,
            "memory_ratio",
            dataset_dir / f"{dataset_label}_memory_ratio.csv",
        )
        write_matrix_csv(
            dataset_rows,
            tau_sh_values,
            tau_cand_values,
            "inference_components",
            dataset_dir / f"{dataset_label}_components.csv",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a 2D FACADE threshold grid")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/threshold_matrix_fast_e3"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("outputs/threshold_matrix_fast_e3/summary.csv"),
    )
    parser.add_argument("--device", default="cuda" if fast.torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--probe-batches", type=int, default=2)
    parser.add_argument("--probe-buffer-size", type=int, default=200)
    parser.add_argument("--probe-samples-per-task", type=int, default=20)
    parser.add_argument("--max-train-per-class", type=int, default=20)
    parser.add_argument("--max-test-per-class", type=int, default=20)
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument(
        "--tau-sh-values",
        type=float,
        nargs="+",
        default=None,
        help="Optional row values for tau_sh; defaults to --thresholds.",
    )
    parser.add_argument(
        "--tau-cand-values",
        type=float,
        nargs="+",
        default=None,
        help="Optional column values for tau_cand; defaults to --thresholds.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(fast.DATASET_BY_LABEL),
        default=["cifar100_20t"],
    )
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = [float(value) for value in args.thresholds]
    tau_sh_values = [float(value) for value in (args.tau_sh_values or thresholds)]
    tau_cand_values = [float(value) for value in (args.tau_cand_values or thresholds)]
    datasets = [fast.DATASET_BY_LABEL[label] for label in args.datasets]
    runs = [
        MatrixRunConfig(
            dataset=dataset,
            sweep="grid",
            threshold=tau_sh,
            tau_sh=tau_sh,
            tau_cand=tau_cand,
        )
        for dataset in datasets
        for tau_sh in tau_sh_values
        for tau_cand in tau_cand_values
    ]

    rows: list[dict[str, object]] = []
    for dataset in datasets:
        dataset_runs = [run for run in runs if run.dataset == dataset]
        print(
            f"Running 2D matrix for {dataset.label}: "
            f"{len(tau_sh_values)}x{len(tau_cand_values)}={len(dataset_runs)} settings"
        )
        rows.extend(fast.run_dataset(dataset, dataset_runs, args))

    fast.write_csv(rows, args.summary)
    write_dataset_matrices(rows, args.output_dir)
    print(f"Saved matrix summary to {args.summary}")
    print(f"Saved matrices to {args.output_dir / 'matrices'}")


if __name__ == "__main__":
    main()
