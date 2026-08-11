"""Run Embodied-Ego-B 10T experiments for Table 1 (epochs=3).

This runs all methods on the IMPACT classes 51-100 benchmark with epochs=3,
matching the hyperparameters used in the paper's main Table 1.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PYTHON = sys.executable
OUT_DIR = Path(os.environ.get("EGOB_OUT", "outputs/embodied_ego_b_e3"))
LOG_DIR = OUT_DIR / "logs"

METHODS = ["linear_probe", "baseline_a", "dual_lora", "inflora", "facade"]
SEEDS = [0, 1, 2]
DATASET = "embodied_ego_b"
DATA_ROOT = "data/embodied-ego-b"
NUM_TASKS = 10
CLASSES_PER_TASK = 5

MAX_ATTEMPTS = 3


def build_command(seed: int, method: str, output: Path) -> list[str]:
    return [
        PYTHON, "-u", "experiment.py",
        "--dataset", DATASET,
        "--data-root", DATA_ROOT,
        "--num-tasks", str(NUM_TASKS),
        "--classes-per-task", str(CLASSES_PER_TASK),
        "--seed", str(seed),
        "--epochs", "3",
        "--batch-size", "8",
        "--num-workers", "0",
        "--lr", "0.001",
        "--weight-decay", "0.01",
        "--rank", "4",
        "--alpha", "8.0",
        "--threshold", "0.7",
        "--candidate-threshold", "0.7",
        "--probe-buffer-size", "200",
        "--probe-samples-per-task", "20",
        "--max-train-per-class", "20",
        "--max-test-per-class", "20",
        "--train-head",
        "--no-save-states",
        "--methods", method,
        "--output", str(output),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="*", default=METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    jobs = [
        (seed, method)
        for seed in args.seeds
        for method in args.methods
    ]
    print(f"Embodied-Ego-B 10T: {len(jobs)} jobs (epochs=3)", flush=True)

    started_all = time.time()
    done = skipped = failed = 0
    for index, (seed, method) in enumerate(jobs, start=1):
        tag = f"seed{seed}_{method}"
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
                    build_command(seed, method, output),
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
            print(f"[{index}/{len(jobs)}] GIVING UP on {tag}", flush=True)

        attempted = done + failed
        elapsed_all = (time.time() - started_all) / 60
        if attempted:
            remaining = len(jobs) - index
            eta = elapsed_all / attempted * remaining
            print(f"    progress: {done} ok / {failed} failed / {skipped} skipped | "
                  f"elapsed {elapsed_all:.0f}m | eta ~{eta:.0f}m", flush=True)

    print(f"\nALL DONE: {done} ok, {failed} failed, {skipped} skipped", flush=True)


if __name__ == "__main__":
    main()
