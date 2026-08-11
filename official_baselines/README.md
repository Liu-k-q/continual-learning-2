# Official Baseline Runners

This folder documents how official third-party baseline code is used for the
paper. The goal is to keep official baselines separate from the lightweight
in-project style baselines in `experiment.py`.

## Available Official Code

- `L2P` and `DualPrompt`: official JAX implementation in
  `../第三方官方实现/l2p-main`.
- `InfLoRA`: official CVPR 2024 PyTorch implementation in
  `../第三方官方实现/InfLoRA-main`.

## Not Yet Available

- `DualLoRA`: no clearly identifiable official continual-learning repository
  was found locally or via repository search. Until an official source is
  provided, the in-project `DualLoRA-style` implementation must not be reported
  as a strict official reproduction.

## Why Official Baselines Are External Runners

The official implementations use their own frameworks, datasets, training
protocols, and logging formats:

- L2P/DualPrompt uses JAX, TensorFlow 2.5, TFDS, and a `.npz` ViT checkpoint.
- InfLoRA uses Python 3.8, PyTorch 1.10, torchvision 0.11.1, and timm 0.6.7.

Importing these implementations into the current Python 3.14 / torchvision
experiment script would no longer be a strict official reproduction. The runner
therefore invokes the original `main.py` files from the official repositories.

## Example Commands

InfLoRA official ImageNet-R 10-task:

```powershell
python official_baselines/run_official_baseline.py `
  --method inflora `
  --repo "第三方官方实现/InfLoRA-main" `
  --config configs/mimg10_inflora.json `
  --device 0 `
  --output outputs/official_inflora_mimg10.json
```

DualPrompt official ImageNet-R:

```powershell
python official_baselines/run_official_baseline.py `
  --method dualprompt `
  --repo "第三方官方实现/l2p-main" `
  --config configs/imr_dualprompt.py `
  --workdir outputs/official_dualprompt_imr `
  --init-checkpoint path/to/ViT-B_16.npz `
  --output outputs/official_dualprompt_imr.json
```

L2P official CIFAR-100:

```powershell
python official_baselines/run_official_baseline.py `
  --method l2p `
  --repo "第三方官方实现/l2p-main" `
  --config configs/cifar100_l2p.py `
  --workdir outputs/official_l2p_cifar100 `
  --init-checkpoint path/to/ViT-B_16.npz `
  --output outputs/official_l2p_cifar100.json
```

