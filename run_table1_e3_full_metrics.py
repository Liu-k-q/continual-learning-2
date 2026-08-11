"""Run Table 1 configurations with epochs=3.

This mirrors run_table1_full_metrics.py but stores outputs separately so the
original epochs=1 results are preserved. Jobs run sequentially and are skipped
when their result.json already exists.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


PYTHON = sys.executable
OUT_DIR = Path(os.environ.get("TABLE1_E3_OUT", "outputs/table1_e3_full_metrics"))
LOG_DIR = OUT_DIR / "logs"

METHODS = ["linear_probe", "baseline_a", "dual_lora", "inflora", "facade"]
SEEDS = [0, 1, 2]

DATASETS = {
    "cifar100_20t": ("cifar100", "./data", 20, 5),
    "imagenet_r_10t": ("imagenet_r", "data/imagenet-r-split", 10, 20),
    "imagenet_r_20t": ("imagenet_r", "data/imagenet-r-split", 20, 10),
    "imagenet_r_40t": ("imagenet_r", "data/imagenet-r-split", 40, 5),
}

DATASET_ORDER = ["cifar100_20t", "imagenet_r_10t", "imagenet_r_20t", "imagenet_r_40t"]
MAX_ATTEMPTS = 3


def build_command(ds_key: str, seed: int, method: str, output: Path) -> list[str]:
    dataset, data_root, num_tasks, classes_per_task = DATASETS[ds_key]
    return [
        PYTHON,
        "-u",
        "experiment.py",
        "--dataset",
        dataset,
        "--data-root",
        data_root,
        "--num-tasks",
        str(num_tasks),
        "--classes-per-task",
        str(classes_per_task),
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
        "0.7",
        "--candidate-threshold",
        "0.7",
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
        method,
        "--output",
        str(output),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASET_ORDER)
    parser.add_argument("--methods", nargs="*", default=METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    jobs = [
        (ds, seed, method)
        for ds in args.datasets
        for seed in args.seeds
        for method in args.methods
    ]
    print(f"{len(jobs)} epochs=3 jobs queued (sequential)", flush=True)

    started_all = time.time()
    done = skipped = failed = 0
    for index, (ds_key, seed, method) in enumerate(jobs, start=1):
        tag = f"{ds_key}_seed{seed}_{method}"
        job_dir = OUT_DIR / tag
        job_dir.mkdir(parents=True, exist_ok=True)
        output = job_dir / "result.json"
        log_path = LOG_DIR / f"{tag}.log"
        if output.exists():
            skipped += 1
            print(f"[{index}/{len(jobs)}] skip {tag}", flush=True)
            continue

        ok = False
        for attempt in range(1, MAX_ATTEMPTS + 1):
            print(f"[{index}/{len(jobs)}] start {tag} attempt {attempt}", flush=True)
            started = time.time()
            with log_path.open("w", encoding="utf-8") as log_file:
                proc = subprocess.run(
                    build_command(ds_key, seed, method, output),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=env,
                )
            elapsed = (time.time() - started) / 60
            if proc.returncode == 0 and output.exists():
                ok = True
                print(f"[{index}/{len(jobs)}] OK {tag} in {elapsed:.1f} min", flush=True)
                break
            print(f"[{index}/{len(jobs)}] FAILED rc={proc.returncode} {tag} after {elapsed:.1f} min", flush=True)
            time.sleep(20)

        if ok:
            done += 1
        else:
            failed += 1
            print(f"[{index}/{len(jobs)}] GIVING UP on {tag}, see {log_path}", flush=True)

        attempted = done + failed
        elapsed_all = (time.time() - started_all) / 60
        if attempted:
            remaining = len(jobs) - index
            eta = elapsed_all / attempted * remaining
            print(
                f"    progress: {done} ok / {failed} failed / {skipped} skipped | "
                f"elapsed {elapsed_all:.0f} min | eta ~{eta:.0f} min",
                flush=True,
            )
    print(f"ALL DONE: {done} ok, {failed} failed, {skipped} skipped", flush=True)


if __name__ == "__main__":
    main()
