"""Run FACADE-only operating points for the paper tables.

This keeps all non-FACADE baselines untouched and reruns only FACADE with
explicit threshold pairs. Use conda hand2 for these ML jobs.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


PYTHON = sys.executable
OUT_DIR = Path(os.environ.get("FACADE_OP_OUT", "outputs/facade_operating_points_e3"))
LOG_DIR = OUT_DIR / "logs"
SEEDS = [0, 1, 2]


@dataclass(frozen=True)
class DatasetConfig:
    key: str
    dataset: str
    data_root: str
    num_tasks: int
    classes_per_task: int


DATASETS = {
    "cifar100_20t": DatasetConfig("cifar100_20t", "cifar100", "./data", 20, 5),
    "imagenet_r_10t": DatasetConfig("imagenet_r_10t", "imagenet_r", "data/imagenet-r-split", 10, 20),
    "imagenet_r_20t": DatasetConfig("imagenet_r_20t", "imagenet_r", "data/imagenet-r-split", 20, 10),
    "imagenet_r_40t": DatasetConfig("imagenet_r_40t", "imagenet_r", "data/imagenet-r-split", 40, 5),
    "embodied_ego_10t": DatasetConfig("embodied_ego_10t", "embodied_ego", "data/embodied-ego", 10, 5),
    "embodied_ego_b_10t": DatasetConfig("embodied_ego_b_10t", "embodied_ego_b", "data/embodied-ego-b", 10, 5),
}


OPERATING_POINTS = {
    # A memory-accuracy trade-off point selected from the threshold sensitivity trend.
    "balanced": (0.6, 0.7),
    # Aggressive shared matching for the deployment footprint table.
    "mem": (0.0, 0.7),
    # Aggressive candidate promotion while keeping shared matching strict.
    "mem_cand08": (0.8, 0.0),
}


def build_command(dataset: DatasetConfig, seed: int, tau_sh: float, tau_cand: float, output: Path) -> list[str]:
    return [
        PYTHON,
        "-u",
        "experiment.py",
        "--dataset",
        dataset.dataset,
        "--data-root",
        dataset.data_root,
        "--num-tasks",
        str(dataset.num_tasks),
        "--classes-per-task",
        str(dataset.classes_per_task),
        "--seed",
        str(seed),
        "--epochs",
        "3",
        "--batch-size",
        "8",
        "--num-workers",
        "0",
        "--lr",
        "0.001",
        "--weight-decay",
        "0.01",
        "--rank",
        "4",
        "--alpha",
        "8.0",
        "--threshold",
        str(tau_sh),
        "--candidate-threshold",
        str(tau_cand),
        "--probe-buffer-size",
        "200",
        "--probe-samples-per-task",
        "20",
        "--max-train-per-class",
        "20",
        "--max-test-per-class",
        "20",
        "--train-head",
        "--no-save-states",
        "--methods",
        "facade",
        "--output",
        str(output),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--ops", nargs="*", default=list(OPERATING_POINTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    jobs = []
    for ds_key in args.datasets:
        dataset = DATASETS[ds_key]
        for op in args.ops:
            tau_sh, tau_cand = OPERATING_POINTS[op]
            for seed in args.seeds:
                jobs.append((dataset, op, tau_sh, tau_cand, seed))

    print(f"{len(jobs)} FACADE operating-point jobs queued", flush=True)
    started_all = time.time()
    done = skipped = failed = 0
    for index, (dataset, op, tau_sh, tau_cand, seed) in enumerate(jobs, start=1):
        tag = f"{dataset.key}_{op}_seed{seed}"
        job_dir = OUT_DIR / tag
        job_dir.mkdir(parents=True, exist_ok=True)
        output = job_dir / "result.json"
        log_path = LOG_DIR / f"{tag}.log"
        if output.exists():
            skipped += 1
            print(f"[{index}/{len(jobs)}] skip {tag}", flush=True)
            continue

        print(f"[{index}/{len(jobs)}] start {tag} tau_sh={tau_sh} tau_cand={tau_cand}", flush=True)
        started = time.time()
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.run(
                build_command(dataset, seed, tau_sh, tau_cand, output),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
        elapsed = (time.time() - started) / 60
        if proc.returncode == 0 and output.exists():
            done += 1
            print(f"[{index}/{len(jobs)}] OK {tag} in {elapsed:.1f} min", flush=True)
        else:
            failed += 1
            print(f"[{index}/{len(jobs)}] FAILED rc={proc.returncode} {tag}, see {log_path}", flush=True)

        attempted = done + failed
        if attempted:
            elapsed_all = (time.time() - started_all) / 60
            eta = elapsed_all / attempted * (len(jobs) - index)
            print(f"    progress {done} ok / {failed} failed / {skipped} skipped | eta ~{eta:.0f} min", flush=True)

    print(f"ALL DONE: {done} ok, {failed} failed, {skipped} skipped", flush=True)


if __name__ == "__main__":
    main()
