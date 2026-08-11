"""Run decoupled FACADE threshold sweeps and summarize the results.

The script runs two sweeps on CIFAR-100 20T and ImageNet-R 40T:
  A. fix candidate threshold at 0.7 and sweep shared threshold.
  B. fix shared threshold at 0.7 and sweep candidate threshold.

Each run delegates to experiment.py with --methods facade and writes one JSON
file. A compact CSV summary is produced after all runs finish.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    num_tasks: int
    classes_per_task: int


DATASETS = (
    DatasetConfig("cifar100", num_tasks=20, classes_per_task=5),
    DatasetConfig("imagenet_r", num_tasks=40, classes_per_task=5),
)


@dataclass(frozen=True)
class SweepRun:
    dataset: DatasetConfig
    sweep: str
    threshold: float
    shared_threshold: float
    candidate_threshold: float

    @property
    def stem(self) -> str:
        value = f"{self.threshold:.1f}".replace(".", "p")
        return f"{self.dataset.name}_{self.sweep}_{value}"


def build_runs(datasets: Sequence[DatasetConfig], thresholds: Iterable[float]) -> list[SweepRun]:
    runs: list[SweepRun] = []
    for dataset in datasets:
        for threshold in thresholds:
            runs.append(
                SweepRun(
                    dataset=dataset,
                    sweep="tau_sh",
                    threshold=threshold,
                    shared_threshold=threshold,
                    candidate_threshold=0.7,
                )
            )
        for threshold in thresholds:
            runs.append(
                SweepRun(
                    dataset=dataset,
                    sweep="tau_cand",
                    threshold=threshold,
                    shared_threshold=0.7,
                    candidate_threshold=threshold,
                )
            )
    return runs


def run_experiment(run: SweepRun, args: argparse.Namespace, output_path: Path) -> None:
    data_root = args.data_root
    if run.dataset.name == "imagenet_r" and data_root == Path("data"):
        data_root = Path("data/imagenet-r-split")

    command = [
        sys.executable,
        str(args.experiment_script),
        "--dataset",
        run.dataset.name,
        "--data-root",
        str(data_root),
        "--output",
        str(output_path),
        "--seed",
        str(args.seed),
        "--num-tasks",
        str(run.dataset.num_tasks),
        "--classes-per-task",
        str(run.dataset.classes_per_task),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--rank",
        str(args.rank),
        "--alpha",
        str(args.alpha),
        "--threshold",
        str(run.shared_threshold),
        "--candidate-threshold",
        str(run.candidate_threshold),
        "--probe-buffer-size",
        str(args.probe_buffer_size),
        "--probe-samples-per-task",
        str(args.probe_samples_per_task),
        "--methods",
        "facade",
    ]
    if args.device:
        command.extend(["--device", args.device])
    if args.max_train_per_class is not None:
        command.extend(["--max-train-per-class", str(args.max_train_per_class)])
    if args.max_test_per_class is not None:
        command.extend(["--max-test-per-class", str(args.max_test_per_class)])
    if args.no_download:
        command.append("--no-download")
    if args.train_head:
        command.append("--train-head")

    print(
        f"Running {run.dataset.name} {run.sweep}={run.threshold:.1f} "
        f"(tau_sh={run.shared_threshold:.1f}, tau_cand={run.candidate_threshold:.1f})"
    )
    subprocess.run(command, check=True)


def summarize_result(run: SweepRun, output_path: Path) -> dict[str, object]:
    with output_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    facade = data["results"]["facade"]
    mechanism = facade.get("mechanism_summary", {})
    return {
        "dataset": run.dataset.name,
        "sweep": run.sweep,
        "threshold": run.threshold,
        "tau_sh": run.shared_threshold,
        "tau_cand": run.candidate_threshold,
        "seed": data.get("config", {}).get("seed"),
        "avg_acc": facade["average_accuracy"],
        "forgetting": facade["forgetting"],
        "inference_components": mechanism.get("inference_components_total"),
        "memory_ratio": mechanism.get("memory_ratio_vs_independent_inference"),
        "shared": facade.get("shared_components", 0),
        "private": facade.get("private_components", 0),
        "candidates": facade.get("candidate_components", 0),
        "promotions": len(facade.get("promotion_records", [])),
        "alignments": len(facade.get("alignment_records", [])),
        "json_path": str(output_path),
    }


def write_csv(rows: Sequence[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "sweep",
        "threshold",
        "tau_sh",
        "tau_cand",
        "seed",
        "avg_acc",
        "forgetting",
        "inference_components",
        "memory_ratio",
        "shared",
        "private",
        "candidates",
        "promotions",
        "alignments",
        "json_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FACADE threshold sweeps")
    parser.add_argument("--experiment-script", type=Path, default=Path("experiment.py"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threshold_sweep_trainhead"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/threshold_sweep_trainhead/summary.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--probe-buffer-size", type=int, default=200)
    parser.add_argument("--probe-samples-per-task", type=int, default=20)
    parser.add_argument("--max-train-per-class", type=int, default=20)
    parser.add_argument("--max-test-per-class", type=int, default=20)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--train-head", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in build_runs(DATASETS, THRESHOLDS):
        output_path = args.output_dir / f"{run.stem}.json"
        if not (args.skip_existing and output_path.exists()):
            run_experiment(run, args, output_path)
        rows.append(summarize_result(run, output_path))

    write_csv(rows, args.summary)
    print(f"Saved threshold sweep summary to {args.summary}")


if __name__ == "__main__":
    main()
