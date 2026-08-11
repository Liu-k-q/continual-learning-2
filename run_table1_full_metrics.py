"""Re-run every Table 1 configuration and record ACC / Precision / Recall / F1.

Experiment settings are identical to the runs that produced the published
Table 1 (verified against outputs/multiseed_main_summary.md), so the accuracy
column must reproduce exactly. The only change is that experiment.py now also
stores macro-averaged precision/recall/F1 alongside every accuracy entry.

Execution notes
---------------
* Jobs run strictly one at a time. Two concurrent CUDA processes on this 8 GB
  laptop GPU produced access violations (0xC0000005) and bogus OOM errors
  ("6.45 GiB free" while failing a 20 MiB allocation), so parallelism is off.
* One process per (dataset, seed, method). Each run_* function re-seeds with
  set_seed(args.seed), so splitting methods into separate processes yields the
  same numbers as running them together, while a crash now costs one method
  instead of a whole dataset/seed.
* Finished methods are skipped, so the script can simply be re-run to resume.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PYTHON = sys.executable
OUT_DIR = Path(os.environ.get("TABLE1_OUT", "outputs/table1_full_metrics"))
LOG_DIR = OUT_DIR / "logs"

METHODS = ["linear_probe", "baseline_a", "baseline_b", "dual_lora", "inflora", "facade"]
SEEDS = [0, 1, 2]

# name -> (dataset, data_root, num_tasks, classes_per_task)
DATASETS = {
    "cifar100_20t": ("cifar100", "./data", 20, 5),
    "imagenet_r_10t": ("imagenet_r", "data/imagenet-r-split", 10, 20),
    "imagenet_r_20t": ("imagenet_r", "data/imagenet-r-split", 20, 10),
    "imagenet_r_40t": ("imagenet_r", "data/imagenet-r-split", 40, 5),
    "embodied_ego_10t": ("embodied_ego", "data/embodied-ego", 10, 5),
}

# cheapest first, so problems surface early
DATASET_ORDER = ["cifar100_20t", "imagenet_r_10t", "imagenet_r_20t", "imagenet_r_40t"]

MAX_ATTEMPTS = 5


def build_command(ds_key: str, seed: int, method: str, output: Path) -> list[str]:
    dataset, data_root, num_tasks, classes_per_task = DATASETS[ds_key]
    return [
        PYTHON, "-u", "experiment.py",
        "--dataset", dataset,
        "--data-root", data_root,
        "--num-tasks", str(num_tasks),
        "--classes-per-task", str(classes_per_task),
        "--seed", str(seed),
        # frozen to match the original Table 1 runs
        "--epochs", "1",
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
    parser.add_argument("--datasets", nargs="*", default=DATASET_ORDER)
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    # expandable_segments is unsupported on this Windows build (warns + no-op),
    # so cap the largest cached split instead to curb fragmentation OOM.
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

    jobs = [
        (ds, seed, method)
        for ds in args.datasets
        for seed in SEEDS
        for method in METHODS
    ]
    print(f"{len(jobs)} jobs queued (sequential)", flush=True)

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
            suffix = "" if attempt == 1 else f" (attempt {attempt})"
            print(f"[{index}/{len(jobs)}] start {tag}{suffix}", flush=True)
            started = time.time()
            # Open a per-job log, tolerating transient Windows file locks
            # (antivirus scan or a lingering handle on the path) so a single
            # locked log file can never kill the whole orchestrator run.
            log_file = None
            for cand in [log_path] + [LOG_DIR / f"{tag}_{i}.log" for i in range(2, 6)]:
                try:
                    log_file = open(cand, "w", encoding="utf-8")
                    break
                except (PermissionError, OSError):
                    continue
            if log_file is None:
                log_file = subprocess.DEVNULL  # last resort: keep running
            try:
                proc = subprocess.run(
                    build_command(ds_key, seed, method, output),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=env,
                )
            finally:
                if log_file is not subprocess.DEVNULL:
                    log_file.close()
            elapsed = (time.time() - started) / 60

            if proc.returncode == 0 and output.exists():
                ok = True
                print(f"[{index}/{len(jobs)}] OK {tag} in {elapsed:.1f} min", flush=True)
                break

            print(
                f"[{index}/{len(jobs)}] FAILED rc={proc.returncode} {tag} "
                f"after {elapsed:.1f} min",
                flush=True,
            )
            # let the GPU settle before retrying
            time.sleep(20)

        if ok:
            done += 1
        else:
            failed += 1
            print(f"[{index}/{len(jobs)}] GIVING UP on {tag}, see {log_path}", flush=True)

        elapsed_all = (time.time() - started_all) / 60
        attempted = done + failed
        if attempted:
            remaining = len(jobs) - index
            eta = elapsed_all / attempted * remaining
            print(
                f"    progress: {done} ok / {failed} failed / {skipped} skipped | "
                f"elapsed {elapsed_all:.0f} min | eta ~{eta:.0f} min",
                flush=True,
            )

    print(
        f"ALL DONE: {done} ok, {failed} failed, {skipped} skipped "
        f"in {(time.time() - started_all) / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
