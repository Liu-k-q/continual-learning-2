"""Run official third-party continual-learning baselines.

This script intentionally calls each official repository's own entry point
instead of importing the lightweight style baselines from this project.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | None, base: Path = ROOT) -> Path | None:
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


def run_command(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> int:
    print("Running:", " ".join(command))
    print("Working directory:", cwd)
    completed = subprocess.run(command, cwd=str(cwd), env=env)
    return int(completed.returncode)


def latest_inflora_log(repo: Path) -> Path | None:
    logs = sorted(repo.glob("logs/**/*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def parse_inflora_log(log_path: Path | None) -> dict[str, Any]:
    if log_path is None or not log_path.exists():
        return {"log_path": None, "parsed": False}
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    result: dict[str, Any] = {"log_path": str(log_path), "parsed": True}
    patterns = {
        "cnn_top1_curve": r"CNN top1 curve:\s*(\[[^\]]*\])",
        "cnn_top1_with_task_curve": r"CNN top1 with task curve:\s*(\[[^\]]*\])",
        "cnn_top1_task_curve": r"CNN top1 task curve:\s*(\[[^\]]*\])",
    }
    for key, pattern in patterns.items():
        matches = re.findall(pattern, text)
        if matches:
            try:
                result[key] = json.loads(matches[-1].replace("'", '"'))
            except json.JSONDecodeError:
                result[key] = matches[-1]
    curve = result.get("cnn_top1_with_task_curve") or result.get("cnn_top1_curve")
    if isinstance(curve, list) and curve:
        result["final_top1"] = curve[-1]
    return result


def parse_l2p_tensorboard(workdir: Path) -> dict[str, Any]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as exc:  # pragma: no cover - optional dependency
        return {
            "workdir": str(workdir),
            "parsed": False,
            "reason": f"tensorboard is unavailable: {exc}",
        }

    event_files = sorted(workdir.glob("**/events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not event_files:
        return {"workdir": str(workdir), "parsed": False, "reason": "no TensorBoard event files found"}

    scalars: dict[str, Any] = {}
    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file))
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            if tag in {"avg_acc", "forgetting", "learning_acc"} or tag.startswith("accuracy_"):
                values = accumulator.Scalars(tag)
                if values:
                    scalars[tag] = values[-1].value
    return {
        "workdir": str(workdir),
        "event_files": [str(p) for p in event_files],
        "parsed": bool(scalars),
        "scalars": scalars,
    }


def run_inflora(args: argparse.Namespace) -> dict[str, Any]:
    repo = resolve_path(args.repo)
    if repo is None:
        raise ValueError("--repo is required for InfLoRA")
    config = resolve_path(args.config, repo)
    if config is None:
        raise ValueError("--config is required for InfLoRA")
    if not (repo / "main.py").exists():
        raise FileNotFoundError(f"Cannot find official InfLoRA main.py under {repo}")
    if not config.exists():
        raise FileNotFoundError(f"Cannot find InfLoRA config {config}")

    command = [sys.executable, "main.py", "--device", args.device, "--config", str(config)]
    code = run_command(command, cwd=repo)
    parsed = parse_inflora_log(latest_inflora_log(repo))
    return {
        "method": "InfLoRA-official",
        "repo": str(repo),
        "config": str(config),
        "returncode": code,
        "result": parsed,
    }


def run_l2p_or_dualprompt(args: argparse.Namespace) -> dict[str, Any]:
    repo = resolve_path(args.repo)
    if repo is None:
        raise ValueError("--repo is required for L2P/DualPrompt")
    config = resolve_path(args.config, repo)
    workdir = resolve_path(args.workdir)
    checkpoint = resolve_path(args.init_checkpoint)
    if config is None or workdir is None or checkpoint is None:
        raise ValueError("--config, --workdir and --init-checkpoint are required for L2P/DualPrompt")
    if not (repo / "main.py").exists():
        raise FileNotFoundError(f"Cannot find official L2P/DualPrompt main.py under {repo}")
    if not config.exists():
        raise FileNotFoundError(f"Cannot find config {config}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Cannot find ViT checkpoint {checkpoint}")
    workdir.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "main.py",
        "--my_config",
        str(config),
        "--workdir",
        str(workdir),
        f"--my_config.init_checkpoint={checkpoint}",
    ]
    code = run_command(command, cwd=repo)
    parsed = parse_l2p_tensorboard(workdir)
    return {
        "method": "L2P-official" if args.method == "l2p" else "DualPrompt-official",
        "repo": str(repo),
        "config": str(config),
        "workdir": str(workdir),
        "init_checkpoint": str(checkpoint),
        "returncode": code,
        "result": parsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official baseline repositories")
    parser.add_argument("--method", choices=["l2p", "dualprompt", "inflora"], required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workdir")
    parser.add_argument("--init-checkpoint")
    args = parser.parse_args()

    if args.method == "inflora":
        summary = run_inflora(args)
    else:
        summary = run_l2p_or_dualprompt(args)

    output = resolve_path(args.output)
    assert output is not None
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved official baseline summary to {output}")
    if summary["returncode"] != 0:
        raise SystemExit(summary["returncode"])


if __name__ == "__main__":
    main()

