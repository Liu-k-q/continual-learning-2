"""Run Embodied-Ego 10T FACADE ablations for the paper.

The commands match the default Embodied-Ego protocol used in the main table:
ViT-B/16, rank-4 LoRA on Q/V, 10 tasks, 5 classes per task, 3 epochs,
and thresholds 0.7/0.7 unless the ablation overrides matching behavior.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


PYTHON = sys.executable
OUT_DIR = Path(os.environ.get("EGO_ABL_OUT", "outputs/embodied_ego_ablation_e3"))
LOG_DIR = OUT_DIR / "logs"
SEEDS = [0, 1, 2]

VARIANTS = {
    "full": [],
    "no_promotion": ["--disable-candidate-promotion"],
    "parameter_matching": ["--match-type", "parameter"],
    "random_matching": ["--match-type", "random"],
}


def build_command(seed: int, variant: str, output: Path) -> list[str]:
    return [
        PYTHON, "-u", "experiment.py",
        "--dataset", "embodied_ego",
        "--data-root", "data/embodied-ego",
        "--num-tasks", "10",
        "--classes-per-task", "5",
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
        "--methods", "facade",
        "--output", str(output),
        *VARIANTS[variant],
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    jobs = [(seed, variant) for seed in args.seeds for variant in args.variants]
    print(f"Embodied-Ego ablation: {len(jobs)} jobs", flush=True)
    started_all = time.time()
    done = skipped = failed = 0

    for index, (seed, variant) in enumerate(jobs, start=1):
        tag = f"seed{seed}_{variant}"
        job_dir = OUT_DIR / tag
        job_dir.mkdir(parents=True, exist_ok=True)
        output = job_dir / "result.json"
        log_path = LOG_DIR / f"{tag}.log"

        if output.exists():
            skipped += 1
            print(f"[{index}/{len(jobs)}] skip {tag}", flush=True)
            continue

        print(f"[{index}/{len(jobs)}] start {tag}", flush=True)
        started = time.time()
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.run(
                build_command(seed, variant, output),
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
            print(f"[{index}/{len(jobs)}] FAILED rc={proc.returncode} {tag} after {elapsed:.1f} min", flush=True)

        attempted = done + failed
        remaining = len(jobs) - index
        elapsed_all = (time.time() - started_all) / 60
        eta = elapsed_all / max(attempted, 1) * remaining
        print(
            f"    progress: {done} ok / {failed} failed / {skipped} skipped | "
            f"elapsed {elapsed_all:.0f}m | eta ~{eta:.0f}m",
            flush=True,
        )

    print(f"\nALL DONE: {done} ok, {failed} failed, {skipped} skipped", flush=True)


if __name__ == "__main__":
    main()
