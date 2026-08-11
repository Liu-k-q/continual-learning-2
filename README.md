# FACADE Continual LoRA Adaptation

This repository contains code, tests, paper sources, and figure assets for the FACADE continual LoRA adaptation project.

FACADE treats LoRA rank-one components as functional atoms and routes reusable shared/private atoms across task-incremental visual adaptation streams. The current project includes experiment scripts, core implementation modules, verification tests, paper drafts, and selected third-party baseline implementations used for reference.

## Repository Scope

- `src/`: core FACADE and LoRA implementation code.
- `tests/`: focused regression tests for memory management, LoRA layers, probe signatures, and dataset preparation.
- `paper/`: LaTeX source files and selected appendix figure assets.
- `official_baselines/`: wrappers for running official baseline implementations.
- `第三方官方实现/`: third-party official/reference implementations retained for comparison.
- `插图/`: selected figure sources and rendered assets used by the paper.

Large datasets, checkpoints, model weights, temporary build outputs, and experiment outputs are intentionally excluded from Git by `.gitignore`.

## Environment

For machine-learning runs, use the conda environment named `hand2`.

