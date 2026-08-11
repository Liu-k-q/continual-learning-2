"""Run a minimal FACADE continual learning experiment on Split CIFAR-100.

The experiment uses task-incremental Split CIFAR-100: 20 tasks, 5 classes per
task, and labels remapped to 0..4 inside each task. The ViT-B/16 pretrained
backbone is frozen. LoRA adapters are injected into ViT attention Q/V
projections.

Compared methods:
    Baseline A: one independent LoRA per task
    Baseline B: one single shared LoRA trained sequentially
    FACADE: train a temporary LoRA per task, then decompose rank components
            into append-only shared and private pools
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from torchvision.datasets.folder import default_loader

from src.baselines import DualPromptVisionTransformer, PromptedVisionTransformer


DEFAULT_NUM_TASKS = 20
DEFAULT_CLASSES_PER_TASK = 5


@dataclass
class Component:
    layer_name: str
    rank_index: int
    A: Tensor
    B: Tensor
    scaling: float
    task_id: int
    signature: Tensor | None = None
    component_id: str | None = None
    usage_count: int = 1

    def clone_detached(self) -> "Component":
        signature = None
        if self.signature is not None:
            signature = self.signature.detach().cpu().clone()
        return Component(
            layer_name=self.layer_name,
            rank_index=self.rank_index,
            A=self.A.detach().cpu().clone(),
            B=self.B.detach().cpu().clone(),
            scaling=self.scaling,
            task_id=self.task_id,
            signature=signature,
            component_id=self.component_id,
            usage_count=self.usage_count,
        )


class ProbeBuffer:
    """Fixed-size FIFO buffer containing observed training samples only."""

    def __init__(self, max_size: int) -> None:
        if max_size <= 0:
            raise ValueError("probe buffer max size must be positive")
        self.max_size = int(max_size)
        self.samples: List[Tensor] = []

    def add(self, samples: Tensor) -> None:
        samples = samples.detach().cpu()
        for sample in samples:
            self.samples.append(sample.clone())
        overflow = len(self.samples) - self.max_size
        if overflow > 0:
            del self.samples[:overflow]

    def sample(self) -> Tensor:
        if not self.samples:
            raise ValueError("probe buffer is empty")
        return torch.stack(self.samples, dim=0)

    def loader(self, batch_size: int) -> DataLoader:
        return DataLoader(self.sample(), batch_size=batch_size, shuffle=False)

    def __len__(self) -> int:
        return len(self.samples)


class CandidatePool:
    """Lightweight pool for components that may become shared later."""

    def __init__(self) -> None:
        self.by_layer: Dict[str, List[Component]] = {}

    def add(self, component: Component) -> Component:
        candidate = component.clone_detached()
        candidate.component_id = candidate.component_id or str(uuid.uuid4())
        self.by_layer.setdefault(candidate.layer_name, []).append(candidate)
        return candidate

    def get(self, layer_name: str) -> List[Component]:
        return self.by_layer.get(layer_name, [])

    def remove(self, layer_name: str, component_id: str | None) -> None:
        if component_id is None:
            return
        self.by_layer[layer_name] = [
            component
            for component in self.by_layer.get(layer_name, [])
            if component.component_id != component_id
        ]

    def __len__(self) -> int:
        return sum(len(components) for components in self.by_layer.values())


def remove_private_component(
    private_pool: Dict[int, List[Component]],
    task_id: int,
    component_id: str | None,
) -> None:
    if component_id is None:
        return
    private_pool[task_id] = [
        component
        for component in private_pool.get(task_id, [])
        if component.component_id != component_id
    ]


class LoRAInjectedLinear(nn.Module):
    """Frozen Linear layer plus trainable LoRA update or component memory."""

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base_layer
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.A = nn.Parameter(torch.empty(rank, self.in_features))
        self.B = nn.Parameter(torch.empty(self.out_features, rank))
        self.component_mode = False
        self.eval_components: List[Component] = []
        self.reset_lora()

    def reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x: Tensor) -> Tensor:
        y = self.base(x)
        if self.component_mode:
            if not self.eval_components:
                return y
            delta = torch.zeros_like(y)
            for component in self.eval_components:
                A = component.A.to(device=x.device, dtype=x.dtype)
                B = component.B.to(device=x.device, dtype=x.dtype)
                hidden = torch.matmul(x, A)
                delta = delta + component.scaling * hidden.unsqueeze(-1) * B
            return y + delta

        hidden = F.linear(x, self.A)
        delta = F.linear(hidden, self.B)
        return y + self.scaling * delta

    def get_components(self, layer_name: str, task_id: int) -> List[Component]:
        return [
            Component(
                layer_name=layer_name,
                rank_index=index,
                A=self.A[index, :],
                B=self.B[:, index],
                scaling=self.scaling,
                task_id=task_id,
            )
            for index in range(self.rank)
        ]

    def component_count(self) -> int:
        return self.rank


class LoRAInjectedMultiheadAttention(nn.Module):
    """Frozen MultiheadAttention with trainable LoRA on Q and V projections."""

    def __init__(self, base_attention: nn.MultiheadAttention, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base_attention
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

        self.embed_dim = base_attention.embed_dim
        self.num_heads = base_attention.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.batch_first = base_attention.batch_first
        self.dropout = base_attention.dropout

        self.q_A = nn.Parameter(torch.empty(rank, self.embed_dim))
        self.q_B = nn.Parameter(torch.empty(self.embed_dim, rank))
        self.v_A = nn.Parameter(torch.empty(rank, self.embed_dim))
        self.v_B = nn.Parameter(torch.empty(self.embed_dim, rank))
        self.component_mode = False
        self.eval_components: List[Component] = []
        self.reset_lora()

    def reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.q_A, a=math.sqrt(5))
        nn.init.zeros_(self.q_B)
        nn.init.kaiming_uniform_(self.v_A, a=math.sqrt(5))
        nn.init.zeros_(self.v_B)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask=None,
        need_weights: bool = True,
        attn_mask=None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        if key_padding_mask is not None:
            raise NotImplementedError("LoRAInjectedMultiheadAttention does not support key_padding_mask yet.")
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        weight = self.base.in_proj_weight
        bias = self.base.in_proj_bias
        q_weight, k_weight, v_weight = weight.chunk(3, dim=0)
        q_bias = k_bias = v_bias = None
        if bias is not None:
            q_bias, k_bias, v_bias = bias.chunk(3, dim=0)

        q = F.linear(query, q_weight, q_bias)
        k = F.linear(key, k_weight, k_bias)
        v = F.linear(value, v_weight, v_bias)

        q = q + self._lora_delta(query, projection="q")
        v = v + self._lora_delta(value, projection="v")

        batch_size, q_len, _ = q.shape
        k_len = k.shape[1]
        q = q.view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        dropout_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch_size, q_len, self.embed_dim)
        output = self.base.out_proj(attn)
        if not self.batch_first:
            output = output.transpose(0, 1)
        return output, None

    def _lora_delta(self, x: Tensor, projection: str) -> Tensor:
        if self.component_mode:
            delta = torch.zeros_like(x)
            suffix = f".{projection}"
            for component in self.eval_components:
                if not component.layer_name.endswith(suffix):
                    continue
                A = component.A.to(device=x.device, dtype=x.dtype)
                B = component.B.to(device=x.device, dtype=x.dtype)
                hidden = torch.matmul(x, A)
                delta = delta + component.scaling * hidden.unsqueeze(-1) * B
            return delta

        if projection == "q":
            hidden = F.linear(x, self.q_A)
            return self.scaling * F.linear(hidden, self.q_B)
        if projection == "v":
            hidden = F.linear(x, self.v_A)
            return self.scaling * F.linear(hidden, self.v_B)
        raise ValueError(f"Unsupported projection {projection!r}")

    def get_components(self, layer_name: str, task_id: int) -> List[Component]:
        components = []
        for index in range(self.rank):
            components.append(
                Component(
                    layer_name=f"{layer_name}.q",
                    rank_index=index,
                    A=self.q_A[index, :],
                    B=self.q_B[:, index],
                    scaling=self.scaling,
                    task_id=task_id,
                )
            )
            components.append(
                Component(
                    layer_name=f"{layer_name}.v",
                    rank_index=index,
                    A=self.v_A[index, :],
                    B=self.v_B[:, index],
                    scaling=self.scaling,
                    task_id=task_id,
                )
            )
        return components

    def component_count(self) -> int:
        return 2 * self.rank


class InfLoRAInjectedMultiheadAttention(nn.Module):
    """InfLoRA-style K/V task slots with SVD-initialized A matrices."""

    def __init__(
        self,
        base_attention: nn.MultiheadAttention,
        rank: int,
        num_tasks: int,
    ) -> None:
        super().__init__()
        self.base = base_attention
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.embed_dim = base_attention.embed_dim
        self.num_heads = base_attention.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.rank = int(rank)
        self.num_tasks = int(num_tasks)
        self.batch_first = base_attention.batch_first
        self.dropout = base_attention.dropout
        self.k_A = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rank, self.embed_dim), requires_grad=False) for _ in range(num_tasks)]
        )
        self.k_B = nn.ParameterList(
            [nn.Parameter(torch.empty(self.embed_dim, self.rank)) for _ in range(num_tasks)]
        )
        self.v_A = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rank, self.embed_dim), requires_grad=False) for _ in range(num_tasks)]
        )
        self.v_B = nn.ParameterList(
            [nn.Parameter(torch.empty(self.embed_dim, self.rank)) for _ in range(num_tasks)]
        )
        self.active_task = -1
        self.cur_matrix = torch.zeros(self.embed_dim, self.embed_dim)
        self.n_cur_matrix = 0
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for task_id in range(self.num_tasks):
            nn.init.kaiming_uniform_(self.k_A[task_id], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.v_A[task_id], a=math.sqrt(5))
            nn.init.zeros_(self.k_B[task_id])
            nn.init.zeros_(self.v_B[task_id])

    def set_active_task(self, task_id: int) -> None:
        self.active_task = int(task_id)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask=None,
        need_weights: bool = True,
        attn_mask=None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        if key_padding_mask is not None:
            raise NotImplementedError("InfLoRAInjectedMultiheadAttention does not support key_padding_mask yet.")
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        self._accumulate_covariance(query)
        weight = self.base.in_proj_weight
        bias = self.base.in_proj_bias
        q_weight, k_weight, v_weight = weight.chunk(3, dim=0)
        q_bias = k_bias = v_bias = None
        if bias is not None:
            q_bias, k_bias, v_bias = bias.chunk(3, dim=0)
        q = F.linear(query, q_weight, q_bias)
        k = F.linear(key, k_weight, k_bias)
        v = F.linear(value, v_weight, v_bias)

        if self.active_task >= 0:
            for task_id in range(self.active_task + 1):
                k = k + self._delta(key, self.k_A[task_id], self.k_B[task_id])
                v = v + self._delta(value, self.v_A[task_id], self.v_B[task_id])

        batch_size, q_len, _ = q.shape
        k_len = k.shape[1]
        q = q.view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        dropout_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal
        )
        attn = attn.transpose(1, 2).contiguous().view(batch_size, q_len, self.embed_dim)
        output = self.base.out_proj(attn)
        if not self.batch_first:
            output = output.transpose(0, 1)
        return output, None

    def _delta(self, x: Tensor, A: Tensor, B: Tensor) -> Tensor:
        hidden = F.linear(x, A)
        return F.linear(hidden, B)

    def _accumulate_covariance(self, x: Tensor) -> None:
        with torch.no_grad():
            flat = x.detach().reshape(-1, x.shape[-1]).cpu()
            cov = flat.t() @ flat / max(flat.shape[0], 1)
            self.cur_matrix = (
                self.cur_matrix * self.n_cur_matrix + cov * flat.shape[0]
            ) / max(self.n_cur_matrix + flat.shape[0], 1)
            self.n_cur_matrix += flat.shape[0]

    def init_task_A(self, task_id: int, projection: Tensor | None = None) -> None:
        cov = self.cur_matrix.clone()
        if projection is not None:
            cov = cov - projection @ cov
        try:
            U, _, _ = torch.linalg.svd(cov, full_matrices=False)
            basis = U[:, : self.rank].t() / math.sqrt(3)
            if basis.shape[0] < self.rank:
                pad = torch.zeros(self.rank - basis.shape[0], self.embed_dim)
                basis = torch.cat([basis, pad], dim=0)
            self.k_A[task_id].data.copy_(basis.to(self.k_A[task_id].device))
            self.v_A[task_id].data.copy_(basis.to(self.v_A[task_id].device))
        finally:
            self.cur_matrix.zero_()
            self.n_cur_matrix = 0

    def current_covariance(self) -> Tensor:
        return self.cur_matrix.clone()

    def clear_covariance(self) -> None:
        self.cur_matrix.zero_()
        self.n_cur_matrix = 0

    def component_count(self) -> int:
        return 2 * self.rank


class TaskSubset(Dataset):
    """Class subset with labels remapped to local task labels."""

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
        class_to_local: Dict[int, int],
        return_metadata: bool = False,
    ) -> None:
        self.dataset = dataset
        self.indices = list(indices)
        self.class_to_local = class_to_local
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        sample = self.dataset[self.indices[item]]
        image, target = sample[:2]
        local_target = self.class_to_local[int(target)]
        if self.return_metadata and len(sample) > 2:
            return image, local_target, sample[2]
        return image, local_target


class ManifestImageDataset(Dataset):
    """Image dataset backed by a CSV manifest with path, label, and split columns."""

    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        root: Path,
        transform,
        class_to_idx: Dict[str, int],
    ) -> None:
        self.root = root
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self.segment_ids: List[str] = []
        for row in rows:
            image_path = row["path"]
            label = row["label"]
            path = Path(image_path)
            if not path.is_absolute():
                path = root / path
            self.samples.append((str(path), class_to_idx[label]))
            self.segment_ids.append(segment_id_from_manifest_row(row))
        self.targets = [target for _, target in self.samples]

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        image = default_loader(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, target, self.segment_ids[index]

    def __len__(self) -> int:
        return len(self.samples)


def segment_id_from_manifest_row(row: Dict[str, str]) -> str:
    path = row["path"]
    match = re.search(r"(.+?)_seg(\d+)_f\d+", Path(path).stem)
    if match:
        return f"{row.get('video_id', '')}:{match.group(1)}:seg{match.group(2)}"
    return f"{row.get('video_id', '')}:{Path(path).stem}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transform(pretrained: bool):
    if pretrained:
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1
        return weights.transforms()
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


def indices_by_class(targets: Sequence[int]) -> Dict[int, List[int]]:
    grouped: Dict[int, List[int]] = {class_id: [] for class_id in sorted(set(map(int, targets)))}
    for index, target in enumerate(targets):
        grouped[int(target)].append(index)
    return grouped


def limited_indices(
    grouped: Dict[int, List[int]],
    class_ids: Sequence[int],
    max_per_class: int | None,
) -> List[int]:
    indices: List[int] = []
    for class_id in class_ids:
        class_indices = grouped[class_id]
        if max_per_class is not None:
            class_indices = class_indices[:max_per_class]
        indices.extend(class_indices)
    return indices


def build_split_cifar100(args) -> List[Dict[str, object]]:
    transform = build_transform(pretrained=not args.no_pretrained)
    train_base = datasets.CIFAR100(
        root=args.data_root,
        train=True,
        transform=transform,
        download=not args.no_download,
    )
    test_base = datasets.CIFAR100(
        root=args.data_root,
        train=False,
        transform=transform,
        download=not args.no_download,
    )

    train_grouped = indices_by_class(train_base.targets)
    test_grouped = indices_by_class(test_base.targets)
    class_order = list(range(100))
    random.Random(args.seed).shuffle(class_order)

    tasks = []
    for task_id in range(args.num_tasks):
        class_ids = class_order[
            task_id * args.classes_per_task : (task_id + 1) * args.classes_per_task
        ]
        class_to_local = {class_id: local for local, class_id in enumerate(class_ids)}
        train_indices = limited_indices(
            train_grouped, class_ids, args.max_train_per_class
        )
        test_indices = limited_indices(test_grouped, class_ids, args.max_test_per_class)
        train_dataset = TaskSubset(train_base, train_indices, class_to_local)
        test_dataset = TaskSubset(test_base, test_indices, class_to_local)
        tasks.append(
            {
                "task_id": task_id,
                "class_ids": class_ids,
                "train_loader": DataLoader(
                    train_dataset,
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=args.device.startswith("cuda"),
                ),
                "test_loader": DataLoader(
                    test_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=args.device.startswith("cuda"),
                ),
            }
        )
    return tasks


def imagefolder_targets(dataset: datasets.ImageFolder) -> List[int]:
    return [target for _, target in dataset.samples]


def find_imagenet_r_split(root: str) -> Tuple[str, str]:
    root_path = Path(root)
    candidates = [
        (root_path / "train", root_path / "test"),
        (root_path / "train", root_path / "val"),
        (root_path / "imagenet-r" / "train", root_path / "imagenet-r" / "test"),
        (root_path / "imagenet-r" / "train", root_path / "imagenet-r" / "val"),
    ]
    for train_dir, test_dir in candidates:
        if train_dir.is_dir() and test_dir.is_dir():
            return str(train_dir), str(test_dir)
    if root_path.is_dir() and any(child.is_dir() for child in root_path.iterdir()):
        return str(root_path), str(root_path)
    raise FileNotFoundError(
        "Could not find ImageNet-R. Expected either data/imagenet-r/train and "
        "data/imagenet-r/test, or class folders directly under --data-root."
    )


def build_split_imagenet_r(args) -> List[Dict[str, object]]:
    transform = build_transform(pretrained=not args.no_pretrained)
    train_dir, test_dir = find_imagenet_r_split(args.data_root)
    train_base = datasets.ImageFolder(train_dir, transform=transform)
    test_base = datasets.ImageFolder(test_dir, transform=transform)
    if train_base.classes != test_base.classes:
        raise ValueError("ImageNet-R train/test class folders must match.")

    total_classes = len(train_base.classes)
    if args.num_tasks * args.classes_per_task > total_classes:
        raise ValueError(
            f"Requested {args.num_tasks * args.classes_per_task} classes, "
            f"but ImageNet-R folder has only {total_classes}."
        )
    train_grouped = indices_by_class(imagefolder_targets(train_base))
    test_grouped = indices_by_class(imagefolder_targets(test_base))
    class_order = list(range(total_classes))
    random.Random(args.seed).shuffle(class_order)

    tasks = []
    for task_id in range(args.num_tasks):
        class_ids = class_order[
            task_id * args.classes_per_task : (task_id + 1) * args.classes_per_task
        ]
        class_to_local = {class_id: local for local, class_id in enumerate(class_ids)}
        train_indices = limited_indices(
            train_grouped, class_ids, args.max_train_per_class
        )
        test_indices = limited_indices(test_grouped, class_ids, args.max_test_per_class)
        tasks.append(
            {
                "task_id": task_id,
                "class_ids": class_ids,
                "train_loader": DataLoader(
                    TaskSubset(train_base, train_indices, class_to_local),
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=args.device.startswith("cuda"),
                ),
                "test_loader": DataLoader(
                    TaskSubset(test_base, test_indices, class_to_local),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=args.device.startswith("cuda"),
                ),
            }
        )
    return tasks


def find_embodied_ego_split(root: str) -> Tuple[str, str] | None:
    root_path = Path(root)
    candidates = [
        (root_path / "train", root_path / "test"),
        (root_path / "train", root_path / "val"),
        (root_path / "embodied-ego" / "train", root_path / "embodied-ego" / "test"),
        (root_path / "embodied-ego" / "train", root_path / "embodied-ego" / "val"),
    ]
    for train_dir, test_dir in candidates:
        if train_dir.is_dir() and test_dir.is_dir():
            return str(train_dir), str(test_dir)
    return None


def load_embodied_ego_manifest(root: str, transform) -> Tuple[ManifestImageDataset, ManifestImageDataset]:
    root_path = Path(root)
    manifest_path = root_path / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Could not find Embodied-Ego data. Expected ImageFolder train/test "
            "directories or data/embodied-ego/manifest.csv."
        )

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Embodied-Ego manifest.csv is empty.")
        normalized = {name.strip().lower(): name for name in reader.fieldnames}
        missing = {"path", "label", "split"} - set(normalized)
        if missing:
            raise ValueError(
                "Embodied-Ego manifest.csv must contain path, label, and split columns; "
                f"missing: {sorted(missing)}"
            )
        rows = [
            {
                "path": row[normalized["path"]].strip(),
                "label": row[normalized["label"]].strip(),
                "split": row[normalized["split"]].strip().lower(),
            }
            for row in reader
        ]

    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = [row for row in rows if row["split"] in {"test", "val"}]
    if not train_rows or not test_rows:
        raise ValueError("Embodied-Ego manifest.csv must contain train and test/val rows.")

    train_labels = {row["label"] for row in train_rows}
    test_labels = {row["label"] for row in test_rows}
    if train_labels != test_labels:
        raise ValueError("Embodied-Ego train and test/val labels must match.")
    class_to_idx = {label: idx for idx, label in enumerate(sorted(train_labels))}
    return (
        ManifestImageDataset(train_rows, root_path, transform, class_to_idx),
        ManifestImageDataset(test_rows, root_path, transform, class_to_idx),
    )


def build_embodied_ego(args) -> List[Dict[str, object]]:
    transform = build_transform(pretrained=not args.no_pretrained)
    split = find_embodied_ego_split(args.data_root)
    if split is None:
        train_base, test_base = load_embodied_ego_manifest(args.data_root, transform)
        class_names = sorted({target for target in train_base.targets})
    else:
        train_dir, test_dir = split
        train_base = datasets.ImageFolder(train_dir, transform=transform)
        test_base = datasets.ImageFolder(test_dir, transform=transform)
        if train_base.classes != test_base.classes:
            raise ValueError("Embodied-Ego train/test class folders must match.")
        class_names = train_base.classes

    total_classes = len(class_names)
    if args.num_tasks * args.classes_per_task > total_classes:
        raise ValueError(
            f"Requested {args.num_tasks * args.classes_per_task} classes, "
            f"but Embodied-Ego has only {total_classes}."
        )

    train_grouped = indices_by_class(imagefolder_targets(train_base))
    test_grouped = indices_by_class(imagefolder_targets(test_base))
    class_order = list(range(total_classes))
    random.Random(args.seed).shuffle(class_order)

    tasks = []
    for task_id in range(args.num_tasks):
        class_ids = class_order[
            task_id * args.classes_per_task : (task_id + 1) * args.classes_per_task
        ]
        class_to_local = {class_id: local for local, class_id in enumerate(class_ids)}
        train_indices = limited_indices(train_grouped, class_ids, args.max_train_per_class)
        test_indices = limited_indices(test_grouped, class_ids, args.max_test_per_class)
        tasks.append(
            {
                "task_id": task_id,
                "class_ids": class_ids,
                "train_loader": DataLoader(
                    TaskSubset(train_base, train_indices, class_to_local),
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=args.device.startswith("cuda"),
                ),
                "test_loader": DataLoader(
                    TaskSubset(
                        test_base,
                        test_indices,
                        class_to_local,
                        return_metadata=getattr(args, "segment_level_voting", False),
                    ),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=args.device.startswith("cuda"),
                ),
            }
        )
    return tasks


def build_task_stream(args) -> List[Dict[str, object]]:
    if args.dataset == "cifar100":
        return build_split_cifar100(args)
    if args.dataset == "imagenet_r":
        return build_split_imagenet_r(args)
    if args.dataset == "embodied_ego":
        return build_embodied_ego(args)
    if args.dataset == "embodied_ego_b":
        return build_embodied_ego(args)
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def freeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def get_parent_module(model: nn.Module, module_name: str) -> Tuple[nn.Module, str]:
    parts = module_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent._modules[part]
    return parent, parts[-1]


def inject_lora(model: nn.Module, rank: int, alpha: float) -> List[str]:
    """Inject LoRA into ViT attention Q/V projections."""

    target_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.MultiheadAttention) and name.endswith("self_attention")
    ]
    for name in target_names:
        parent, child_name = get_parent_module(model, name)
        base_layer = parent._modules[child_name]
        parent._modules[child_name] = LoRAInjectedMultiheadAttention(base_layer, rank, alpha)
    return target_names


def inject_inflora(model: nn.Module, rank: int, num_tasks: int) -> List[str]:
    target_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.MultiheadAttention) and name.endswith("self_attention")
    ]
    for name in target_names:
        parent, child_name = get_parent_module(model, name)
        base_layer = parent._modules[child_name]
        parent._modules[child_name] = InfLoRAInjectedMultiheadAttention(
            base_layer, rank, num_tasks
        )
    return target_names


def iter_lora_layers(model: nn.Module) -> Iterable[Tuple[str, nn.Module]]:
    for name, module in model.named_modules():
        if isinstance(module, (LoRAInjectedLinear, LoRAInjectedMultiheadAttention)):
            yield name, module


def iter_inflora_layers(model: nn.Module) -> Iterable[Tuple[str, InfLoRAInjectedMultiheadAttention]]:
    for name, module in model.named_modules():
        if isinstance(module, InfLoRAInjectedMultiheadAttention):
            yield name, module


def create_model(args) -> nn.Module:
    weights = None if args.no_pretrained else models.ViT_B_16_Weights.IMAGENET1K_V1
    model = models.vit_b_16(weights=weights)
    in_features = model.heads.head.in_features
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 12345)
        model.heads.head = nn.Linear(in_features, args.classes_per_task)

    freeze_all(model)
    inject_lora(model, args.rank, args.alpha)

    for _, layer in iter_lora_layers(model):
        for parameter in layer.parameters():
            if parameter.requires_grad:
                parameter.requires_grad_(False)
        if isinstance(layer, LoRAInjectedLinear):
            layer.A.requires_grad_(True)
            layer.B.requires_grad_(True)
        else:
            layer.q_A.requires_grad_(True)
            layer.q_B.requires_grad_(True)
            layer.v_A.requires_grad_(True)
            layer.v_B.requires_grad_(True)
    train_head = getattr(args, "train_head", False) and not getattr(
        args, "freeze_head", False
    )
    if train_head:
        for parameter in model.heads.parameters():
            parameter.requires_grad_(True)
    return model


def create_linear_probe_model(args) -> nn.Module:
    weights = None if args.no_pretrained else models.ViT_B_16_Weights.IMAGENET1K_V1
    model = models.vit_b_16(weights=weights)
    in_features = model.heads.head.in_features
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 12345)
        model.heads.head = nn.Linear(in_features, args.classes_per_task)
    freeze_all(model)
    for parameter in model.heads.parameters():
        parameter.requires_grad_(True)
    return model


def create_l2p_model(args) -> PromptedVisionTransformer:
    weights = None if args.no_pretrained else models.ViT_B_16_Weights.IMAGENET1K_V1
    vit = models.vit_b_16(weights=weights)
    vit.heads = nn.Identity()
    return PromptedVisionTransformer(
        vit=vit,
        num_classes=args.classes_per_task,
        pool_size=args.l2p_pool_size,
        prompt_length=args.l2p_prompt_length,
        top_k=args.l2p_top_k,
        pull_constraint_coeff=args.l2p_pull_coeff,
    )


def create_dualprompt_model(args) -> DualPromptVisionTransformer:
    weights = None if args.no_pretrained else models.ViT_B_16_Weights.IMAGENET1K_V1
    vit = models.vit_b_16(weights=weights)
    vit.heads = nn.Identity()
    return DualPromptVisionTransformer(
        vit=vit,
        num_classes=args.classes_per_task,
        num_tasks=args.num_tasks,
        global_prompt_length=args.dualprompt_global_length,
        expert_prompt_length=args.dualprompt_expert_length,
        pull_constraint_coeff=args.l2p_pull_coeff,
    )


def create_inflora_model(args) -> nn.Module:
    weights = None if args.no_pretrained else models.ViT_B_16_Weights.IMAGENET1K_V1
    model = models.vit_b_16(weights=weights)
    in_features = model.heads.head.in_features
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 12345)
        model.heads.head = nn.Linear(in_features, args.classes_per_task)
    freeze_all(model)
    inject_inflora(model, args.rank, args.num_tasks)
    for parameter in model.heads.parameters():
        parameter.requires_grad_(False)
    return model


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def lora_component_count(model: nn.Module) -> int:
    return sum(layer.component_count() for _, layer in iter_lora_layers(model))


SAVE_STATES = True  # module-level switch; flipped off by --no-save-states


def save_method_state(output_path: str, method_name: str, task_id: int, state: Dict[str, object]) -> None:
    if not SAVE_STATES:
        return
    state_dir = Path(output_path).parent / "states" / method_name
    state_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, state_dir / f"task_{task_id:02d}.pt")


def get_lora_state(model: nn.Module) -> Dict[str, Dict[str, Tensor]]:
    state = {}
    for name, layer in iter_lora_layers(model):
        if isinstance(layer, LoRAInjectedLinear):
            state[name] = {
                "A": layer.A.detach().cpu().clone(),
                "B": layer.B.detach().cpu().clone(),
            }
        else:
            state[name] = {
                "q_A": layer.q_A.detach().cpu().clone(),
                "q_B": layer.q_B.detach().cpu().clone(),
                "v_A": layer.v_A.detach().cpu().clone(),
                "v_B": layer.v_B.detach().cpu().clone(),
            }
    return state


def load_lora_state(model: nn.Module, state: Dict[str, Dict[str, Tensor]]) -> None:
    with torch.no_grad():
        for name, layer in iter_lora_layers(model):
            if isinstance(layer, LoRAInjectedLinear):
                layer.A.copy_(state[name]["A"].to(layer.A.device))
                layer.B.copy_(state[name]["B"].to(layer.B.device))
            else:
                layer.q_A.copy_(state[name]["q_A"].to(layer.q_A.device))
                layer.q_B.copy_(state[name]["q_B"].to(layer.q_B.device))
                layer.v_A.copy_(state[name]["v_A"].to(layer.v_A.device))
                layer.v_B.copy_(state[name]["v_B"].to(layer.v_B.device))


def components_from_lora_state(
    model: nn.Module,
    state: Dict[str, Dict[str, Tensor]],
    task_id: int,
) -> List[Component]:
    components: List[Component] = []
    for name, layer in iter_lora_layers(model):
        layer_state = state[name]
        if isinstance(layer, LoRAInjectedLinear):
            rank = layer_state["A"].shape[0]
            for index in range(rank):
                components.append(
                    Component(
                        layer_name=name,
                        rank_index=index,
                        A=layer_state["A"][index, :],
                        B=layer_state["B"][:, index],
                        scaling=layer.scaling,
                        task_id=task_id,
                    )
                )
        else:
            rank = layer_state["q_A"].shape[0]
            for index in range(rank):
                components.append(
                    Component(
                        layer_name=f"{name}.q",
                        rank_index=index,
                        A=layer_state["q_A"][index, :],
                        B=layer_state["q_B"][:, index],
                        scaling=layer.scaling,
                        task_id=task_id,
                    )
                )
                components.append(
                    Component(
                        layer_name=f"{name}.v",
                        rank_index=index,
                        A=layer_state["v_A"][index, :],
                        B=layer_state["v_B"][:, index],
                        scaling=layer.scaling,
                        task_id=task_id,
                    )
                )
    return components


def load_dual_lora_state(
    model: nn.Module,
    shared_state: Dict[str, Dict[str, Tensor]],
    private_state: Dict[str, Dict[str, Tensor]],
    task_id: int,
) -> None:
    components = components_from_lora_state(model, shared_state, task_id)
    components.extend(components_from_lora_state(model, private_state, task_id))
    set_component_mode(model, components)


def classifier_head(model: nn.Module) -> nn.Module:
    if hasattr(model, "heads"):
        return model.heads
    if hasattr(model, "head"):
        return model.head
    raise AttributeError(f"{type(model).__name__} does not expose a classifier head")


def reset_classifier_head(model: nn.Module, args) -> None:
    """Reset the current task head while preserving its trainable flags."""
    head = classifier_head(model)
    requires_grad = {name: parameter.requires_grad for name, parameter in head.named_parameters()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 12345)
        for module in head.modules():
            if module is head:
                continue
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        if hasattr(head, "reset_parameters"):
            head.reset_parameters()
    for name, parameter in head.named_parameters():
        if name in requires_grad:
            parameter.requires_grad_(requires_grad[name])


def get_head_state(model: nn.Module) -> Dict[str, Tensor]:
    head = classifier_head(model)
    return {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}


def load_head_state(model: nn.Module, state: Dict[str, Tensor]) -> None:
    classifier_head(model).load_state_dict(state)


def clear_component_mode(model: nn.Module) -> None:
    for _, layer in iter_lora_layers(model):
        layer.component_mode = False
        layer.eval_components = []


def set_component_mode(model: nn.Module, components: Sequence[Component]) -> None:
    grouped: Dict[str, List[Component]] = {}
    for component in components:
        grouped.setdefault(component.layer_name, []).append(component)
    for name, layer in iter_lora_layers(model):
        layer.component_mode = True
        if isinstance(layer, LoRAInjectedMultiheadAttention):
            layer.eval_components = grouped.get(f"{name}.q", []) + grouped.get(
                f"{name}.v", []
            )
        else:
            layer.eval_components = grouped.get(name, [])


def append_unique_component(components: List[Component], component: Component) -> None:
    component_id = component.component_id
    if component_id is None:
        components.append(component)
        return
    if all(existing.component_id != component_id for existing in components):
        components.append(component)


def batch_inputs(batch) -> Tensor:
    if isinstance(batch, Tensor):
        return batch
    if isinstance(batch, (tuple, list)):
        return batch[0]
    if isinstance(batch, dict):
        for key in ("x", "input", "inputs", "image", "images"):
            if key in batch:
                return batch[key]
    raise TypeError("Unsupported batch format for probe data")


def update_probe_buffer(
    probe_buffer: ProbeBuffer,
    dataloader,
    max_samples: int,
) -> None:
    collected = 0
    for batch in dataloader:
        images = batch_inputs(batch)
        remaining = max_samples - collected
        if remaining <= 0:
            break
        probe_buffer.add(images[:remaining])
        collected += min(images.shape[0], remaining)


def train_one_task(model: nn.Module, dataloader, args) -> None:
    model.to(args.device)
    model.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    for _ in range(args.epochs):
        for images, targets in dataloader:
            images = images.to(args.device)
            targets = targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()


def train_prompt_task(model: nn.Module, dataloader, args, task_id: int | None = None) -> None:
    model.to(args.device)
    model.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    for _ in range(args.epochs):
        for images, targets in dataloader:
            images = images.to(args.device)
            targets = targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            if task_id is None:
                logits, prompt_loss = model(images, return_prompt_loss=True)
            else:
                logits, prompt_loss = model(
                    images, task_id=task_id, return_prompt_loss=True
                )
            loss = F.cross_entropy(logits, targets) + prompt_loss
            loss.backward()
            optimizer.step()


# ---------------------------------------------------------------------------
# Classification metrics (macro-averaged precision / recall / F1)
#
# `evaluate` keeps returning plain accuracy so that every existing call site and
# all previously reported numbers stay bit-identical. As a side effect it stores
# the macro-averaged precision/recall/F1 of the most recent evaluation in
# `_LAST_EVAL_PRF`, which the run_* functions read right after calling it.
# ---------------------------------------------------------------------------

_LAST_EVAL_PRF: Dict[str, float] = {
    "precision": math.nan,
    "recall": math.nan,
    "f1": math.nan,
}


def macro_prf(y_true, y_pred) -> Dict[str, float]:
    """Macro-averaged precision / recall / F1 over the classes present in y_true.

    Matches sklearn's `average='macro', zero_division=0` semantics: a class that
    is never predicted contributes precision 0 instead of being dropped.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0:
        return {"precision": math.nan, "recall": math.nan, "f1": math.nan}

    precisions, recalls, f1s = [], [], []
    for label in np.unique(y_true):
        true_mask = y_true == label
        pred_mask = y_pred == label
        tp = float(np.count_nonzero(true_mask & pred_mask))
        fp = float(np.count_nonzero(~true_mask & pred_mask))
        fn = float(np.count_nonzero(true_mask & ~pred_mask))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
    }


def _record_prf(y_true, y_pred) -> None:
    global _LAST_EVAL_PRF
    _LAST_EVAL_PRF = macro_prf(y_true, y_pred)


def last_prf() -> Dict[str, float]:
    """Metrics of the most recent `evaluate` / `evaluate_prompt` call."""
    return dict(_LAST_EVAL_PRF)


@torch.no_grad()
def evaluate_prompt(model: nn.Module, dataloader, device: str, task_id: int | None = None) -> float:
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)
        if task_id is None:
            predictions = model(images).argmax(dim=1)
        else:
            predictions = model(images, task_id=task_id).argmax(dim=1)
        correct += (predictions == targets).sum().item()
        total += targets.numel()
        all_true.append(targets.detach().cpu().numpy())
        all_pred.append(predictions.detach().cpu().numpy())
    _record_prf(
        np.concatenate(all_true) if all_true else np.empty(0),
        np.concatenate(all_pred) if all_pred else np.empty(0),
    )
    return correct / max(total, 1)


@torch.no_grad()
def evaluate(model: nn.Module, dataloader, device: str) -> float:
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    segment_logits: Dict[str, Tensor] = {}
    segment_targets: Dict[str, int] = {}
    for batch in dataloader:
        if len(batch) == 3:
            images, targets, segment_ids = batch
        else:
            images, targets = batch
            segment_ids = None
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        if segment_ids is None:
            predictions = logits.argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += targets.numel()
            all_true.append(targets.detach().cpu().numpy())
            all_pred.append(predictions.detach().cpu().numpy())
        else:
            for logit, target, segment_id in zip(logits.detach().cpu(), targets.detach().cpu(), segment_ids):
                segment_key = str(segment_id)
                if segment_key in segment_logits:
                    segment_logits[segment_key] = segment_logits[segment_key] + logit
                else:
                    segment_logits[segment_key] = logit.clone()
                    segment_targets[segment_key] = int(target.item())
    if segment_logits:
        true = []
        pred = []
        for segment_key in sorted(segment_logits):
            prediction = int(segment_logits[segment_key].argmax().item())
            target = segment_targets[segment_key]
            true.append(target)
            pred.append(prediction)
        y_true = np.asarray(true)
        y_pred = np.asarray(pred)
        correct = int((y_true == y_pred).sum())
        total = int(y_true.size)
        all_true = [y_true]
        all_pred = [y_pred]
    _record_prf(
        np.concatenate(all_true) if all_true else np.empty(0),
        np.concatenate(all_pred) if all_pred else np.empty(0),
    )
    return correct / max(total, 1)


def collect_activations(
    model: nn.Module,
    dataloader,
    device: str,
    probe_batches: int,
) -> Dict[str, Tensor]:
    activations: Dict[str, List[Tensor]] = {}
    handles = []

    def make_hook(layer_name: str):
        def hook(module, inputs):
            if isinstance(module, LoRAInjectedMultiheadAttention):
                activations.setdefault(f"{layer_name}.q", []).append(inputs[0].detach().cpu())
                activations.setdefault(f"{layer_name}.v", []).append(inputs[2].detach().cpu())
            else:
                activations.setdefault(layer_name, []).append(inputs[0].detach().cpu())

        return hook

    for name, layer in iter_lora_layers(model):
        handles.append(layer.register_forward_pre_hook(make_hook(name)))

    was_training = model.training
    model.to(device)
    model.eval()
    try:
        with torch.no_grad():
            for batch_index, batch in enumerate(dataloader):
                if batch_index >= probe_batches:
                    break
                images = batch_inputs(batch)
                model(images.to(device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return {
        layer_name: torch.cat(chunks, dim=0)
        for layer_name, chunks in activations.items()
    }


def component_signature(
    component: Component,
    activations: Tensor | None,
    match_type: str = "functional",
) -> Tensor:
    if match_type == "parameter":
        signature = torch.cat(
            [
                component.A.detach().cpu(),
                component.B.detach().cpu(),
            ],
            dim=0,
        )
        return F.normalize(signature, p=2, dim=0)

    if activations is None:
        raise ValueError("Functional signature requires activations.")

    A = component.A.detach().cpu()
    B = component.B.detach().cpu()
    hidden = torch.matmul(activations, A)
    response = component.scaling * hidden.unsqueeze(-1) * B
    flattened = response.reshape(-1, response.shape[-1])
    signature = torch.cat(
        [
            flattened.mean(dim=0),
            flattened.std(dim=0, unbiased=False),
        ],
        dim=0,
    )
    return F.normalize(signature, p=2, dim=0)


def cosine_match(
    new_signatures: Tensor,
    shared_signatures: Tensor,
    threshold: float,
    match_type: str = "functional",
) -> Tuple[List[int], List[int], Tensor, Tensor]:
    if shared_signatures.numel() == 0:
        best_indices = torch.full((new_signatures.shape[0],), -1, dtype=torch.long)
        best_scores = torch.full((new_signatures.shape[0],), math.nan)
        return [], list(range(new_signatures.shape[0])), best_indices, best_scores
    if match_type == "random":
        scores = torch.rand(
            new_signatures.shape[0],
            shared_signatures.shape[0],
            device=new_signatures.device,
        )
    else:
        scores = F.normalize(new_signatures, p=2, dim=1) @ F.normalize(
            shared_signatures, p=2, dim=1
        ).t()
    best_scores, best_indices = scores.max(dim=1)
    shared_indices = (best_scores >= threshold).nonzero(as_tuple=False).flatten().tolist()
    private_indices = (best_scores < threshold).nonzero(as_tuple=False).flatten().tolist()
    return shared_indices, private_indices, best_indices, best_scores


def make_similarity_diagnostic(
    task_id: int,
    layer_name: str,
    pool_name: str,
    scores: Tensor,
    matched_indices: Sequence[int],
    threshold: float,
    has_candidates: bool,
) -> Dict[str, object]:
    finite_scores = scores[torch.isfinite(scores)] if scores.numel() else scores
    if finite_scores.numel() == 0:
        max_score = math.nan
        mean_score = math.nan
    else:
        max_score = float(finite_scores.max().item())
        mean_score = float(finite_scores.mean().item())
    return {
        "task_id": task_id,
        "layer_name": layer_name,
        "pool": pool_name,
        "has_candidates": has_candidates,
        "threshold": threshold,
        "num_components": int(scores.shape[0]) if scores.ndim > 0 else 0,
        "num_matches": len(matched_indices),
        "max_similarity": max_score,
        "mean_similarity": mean_score,
    }


def pool_component_count(pool: Dict[object, List[Component]]) -> int:
    return sum(len(components) for components in pool.values())


def build_facade_mechanism_summary(
    shared_pool: Dict[str, List[Component]],
    private_pool: Dict[int, List[Component]],
    task_shared_pool: Dict[int, List[Component]],
    candidate_pool: CandidatePool,
    alignment_records: List[Dict[str, object]],
    promotion_records: List[Dict[str, object]],
    components_per_task: int,
) -> Dict[str, object]:
    shared_components = [component for items in shared_pool.values() for component in items]
    usage_counts = [component.usage_count for component in shared_components]
    task_ids = sorted(set(private_pool) | set(task_shared_pool))
    baseline_private_components = len(task_ids) * components_per_task if task_ids else 0
    stored_components = (
        pool_component_count(shared_pool)
        + pool_component_count(private_pool)
        + len(candidate_pool)
    )

    def count_by(records: List[Dict[str, object]], key: str) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for record in records:
            value = str(record.get(key))
            counts[value] = counts.get(value, 0) + 1
        return dict(sorted(counts.items()))

    return {
        "shared_usage_counts": usage_counts,
        "shared_usage_max": max(usage_counts) if usage_counts else 0,
        "shared_usage_mean": float(sum(usage_counts) / len(usage_counts)) if usage_counts else 0.0,
        "num_reused_shared_atoms": sum(1 for value in usage_counts if value > 1),
        "task_shared_counts": {
            str(task_id): len(task_shared_pool.get(task_id, [])) for task_id in task_ids
        },
        "task_private_counts": {
            str(task_id): len(private_pool.get(task_id, [])) for task_id in task_ids
        },
        "alignment_by_task": count_by(alignment_records, "task_id"),
        "alignment_by_layer": count_by(alignment_records, "layer_name"),
        "promotion_by_task": count_by(promotion_records, "task_id"),
        "promotion_by_layer": count_by(promotion_records, "layer_name"),
        "baseline_independent_components": baseline_private_components,
        "stored_components_with_candidates": stored_components,
        "inference_components_total": pool_component_count(shared_pool)
        + pool_component_count(private_pool),
        "memory_ratio_vs_independent_with_candidates": (
            float(stored_components / baseline_private_components)
            if baseline_private_components
            else math.nan
        ),
        "memory_ratio_vs_independent_inference": (
            float(
                (pool_component_count(shared_pool) + pool_component_count(private_pool))
                / baseline_private_components
            )
            if baseline_private_components
            else math.nan
        ),
    }


def extract_components_with_signatures(
    model: nn.Module,
    task_id: int,
    dataloader,
    args,
) -> Dict[str, List[Component]]:
    activations = {}
    if args.match_type != "parameter":
        activations = collect_activations(model, dataloader, args.device, args.probe_batches)
    components_by_layer: Dict[str, List[Component]] = {}
    for name, layer in iter_lora_layers(model):
        layer_components = layer.get_components(layer_name=name, task_id=task_id)
        for component in layer_components:
            component.signature = component_signature(
                component,
                activations.get(component.layer_name),
                match_type=args.match_type,
            )
            components_by_layer.setdefault(component.layer_name, []).append(component)
    return components_by_layer


def average_accuracy(acc_matrix: List[List[float]]) -> float:
    final_row = acc_matrix[-1]
    values = [value for value in final_row if not math.isnan(value)]
    return float(sum(values) / max(len(values), 1))


def forgetting(acc_matrix: List[List[float]]) -> float:
    num_rows = len(acc_matrix)
    if num_rows <= 1:
        return 0.0
    values = []
    for task_id in range(num_rows - 1):
        history = [acc_matrix[row][task_id] for row in range(task_id, num_rows)]
        history = [value for value in history if not math.isnan(value)]
        if history:
            values.append(max(history) - acc_matrix[-1][task_id])
    return float(sum(values) / max(len(values), 1))


def empty_acc_matrix(args) -> List[List[float]]:
    return [[math.nan for _ in range(args.num_tasks)] for _ in range(args.num_tasks)]


PRF_KEYS = ("precision", "recall", "f1")


def empty_prf_matrices(args) -> Dict[str, List[List[float]]]:
    """One T x T matrix per macro metric, mirroring `acc_matrix`."""
    return {key: empty_acc_matrix(args) for key in PRF_KEYS}


def record_prf(prf_matrices: Dict[str, List[List[float]]], row: int, col: int) -> None:
    """Store the metrics of the evaluation that was just executed."""
    metrics = last_prf()
    for key in PRF_KEYS:
        prf_matrices[key][row][col] = metrics[key]


def summarize_prf(prf_matrices: Dict[str, List[List[float]]]) -> Dict[str, object]:
    """Final-row averages (same aggregation rule as `average_accuracy`) + matrices."""
    summary: Dict[str, object] = {}
    for key in PRF_KEYS:
        matrix = prf_matrices[key]
        summary[f"average_{key}"] = average_accuracy(matrix)
        summary[f"{key}_matrix"] = matrix
    return summary


def run_baseline_a(tasks, args) -> Dict[str, object]:
    print("Running Baseline A: independent LoRA per task")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    lora_states = {}
    head_states = {}
    trainable_params = None
    eval_model = create_model(args)
    components_per_task = lora_component_count(eval_model)

    for task in tasks:
        task_id = int(task["task_id"])
        model = create_model(args)
        trainable_params = trainable_parameter_count(model)
        train_one_task(model, task["train_loader"], args)
        lora_states[task_id] = get_lora_state(model)
        head_states[task_id] = get_head_state(model)
        save_method_state(
            args.output,
            "baseline_a",
            task_id,
            {"lora_state": lora_states[task_id], "head_state": head_states[task_id]},
        )

        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            clear_component_mode(eval_model)
            load_lora_state(eval_model, lora_states[eval_task_id])
            load_head_state(eval_model, head_states[eval_task_id])
            acc_matrix[task_id][eval_task_id] = evaluate(
                eval_model, eval_task["test_loader"], args.device
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        print(f"  task {task_id + 1:02d}/{args.num_tasks} done")

    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": 0,
        "private_components": len(lora_states) * lora_component_count(eval_model),
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }


def run_baseline_b(tasks, args) -> Dict[str, object]:
    print("Running Baseline B: single shared LoRA")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    model = create_model(args)
    head_states = {}
    trainable_params = trainable_parameter_count(model)

    for task in tasks:
        task_id = int(task["task_id"])
        if args.train_head:
            reset_classifier_head(model, args)
        train_one_task(model, task["train_loader"], args)
        head_states[task_id] = get_head_state(model)
        save_method_state(
            args.output,
            "baseline_b",
            task_id,
            {"lora_state": get_lora_state(model), "head_state": head_states[task_id]},
        )
        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            load_head_state(model, head_states[eval_task_id])
            acc_matrix[task_id][eval_task_id] = evaluate(
                model, eval_task["test_loader"], args.device
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        load_head_state(model, head_states[task_id])
        print(f"  task {task_id + 1:02d}/{args.num_tasks} done")

    shared_components = lora_component_count(model)
    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": shared_components,
        "private_components": 0,
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }


def run_linear_probe(tasks, args) -> Dict[str, object]:
    print("Running Linear probing")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    head_states = {}
    trainable_params = None
    eval_model = create_linear_probe_model(args)

    for task in tasks:
        task_id = int(task["task_id"])
        model = create_linear_probe_model(args)
        trainable_params = trainable_parameter_count(model)
        train_one_task(model, task["train_loader"], args)
        head_states[task_id] = get_head_state(model)
        save_method_state(
            args.output,
            "linear_probe",
            task_id,
            {"head_state": head_states[task_id]},
        )
        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            load_head_state(eval_model, head_states[eval_task_id])
            acc_matrix[task_id][eval_task_id] = evaluate(
                eval_model, eval_task["test_loader"], args.device
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        print(f"  task {task_id + 1:02d}/{args.num_tasks} done")

    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": 0,
        "private_components": 0,
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }


def run_dual_lora(tasks, args) -> Dict[str, object]:
    print("Running DualLoRA-style shared/private adapter baseline")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    shared_model = create_model(args)
    private_states = {}
    head_states = {}
    trainable_params = trainable_parameter_count(shared_model)

    for task in tasks:
        task_id = int(task["task_id"])
        if args.train_head:
            reset_classifier_head(shared_model, args)
        train_one_task(shared_model, task["train_loader"], args)
        private_model = create_model(args)
        train_one_task(private_model, task["train_loader"], args)
        private_states[task_id] = get_lora_state(private_model)
        head_states[task_id] = get_head_state(private_model)
        save_method_state(
            args.output,
            "dual_lora",
            task_id,
            {
                "shared_lora_state": get_lora_state(shared_model),
                "private_lora_state": private_states[task_id],
                "head_state": head_states[task_id],
            },
        )

        shared_state = get_lora_state(shared_model)
        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            eval_model = create_model(args)
            load_dual_lora_state(
                eval_model,
                shared_state,
                private_states[eval_task_id],
                task_id=eval_task_id,
            )
            load_head_state(eval_model, head_states[eval_task_id])
            acc_matrix[task_id][eval_task_id] = evaluate(
                eval_model, eval_task["test_loader"], args.device
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        print(f"  task {task_id + 1:02d}/{args.num_tasks} done")

    component_count = lora_component_count(shared_model)
    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": component_count,
        "private_components": len(private_states) * component_count,
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }


def run_l2p(tasks, args) -> Dict[str, object]:
    print("Running L2P-style prompt baseline")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    model = create_l2p_model(args)
    head_states = {}
    trainable_params = trainable_parameter_count(model)

    for task in tasks:
        task_id = int(task["task_id"])
        reset_classifier_head(model, args)
        train_prompt_task(model, task["train_loader"], args)
        head_states[task_id] = get_head_state(model)
        save_method_state(
            args.output,
            "l2p",
            task_id,
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "head_state": head_states[task_id],
            },
        )
        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            load_head_state(model, head_states[eval_task_id])
            acc_matrix[task_id][eval_task_id] = evaluate(
                model, eval_task["test_loader"], args.device
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        load_head_state(model, head_states[task_id])
        print(f"  task {task_id + 1:02d}/{args.num_tasks} done")

    prompt_params = model.prompt.numel() + model.prompt_key.numel()
    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": prompt_params,
        "private_components": 0,
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }


def run_dualprompt(tasks, args) -> Dict[str, object]:
    print("Running DualPrompt-style prompt baseline")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    model = create_dualprompt_model(args)
    head_states = {}
    trainable_params = trainable_parameter_count(model)

    for task in tasks:
        task_id = int(task["task_id"])
        reset_classifier_head(model, args)
        train_prompt_task(model, task["train_loader"], args, task_id=task_id)
        head_states[task_id] = get_head_state(model)
        save_method_state(
            args.output,
            "dualprompt",
            task_id,
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "head_state": head_states[task_id],
            },
        )
        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            load_head_state(model, head_states[eval_task_id])
            acc_matrix[task_id][eval_task_id] = evaluate_prompt(
                model, eval_task["test_loader"], args.device, task_id=eval_task_id
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        load_head_state(model, head_states[task_id])
        print(f"  task {task_id + 1:02d}/{args.num_tasks} done")

    prompt_params = (
        model.global_prompt.numel()
        + model.expert_prompt.numel()
        + model.expert_key.numel()
    )
    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": prompt_params,
        "private_components": 0,
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }


def set_inflora_task(model: nn.Module, task_id: int) -> None:
    for _, layer in iter_inflora_layers(model):
        layer.set_active_task(task_id)


def configure_inflora_trainable(model: nn.Module, task_id: int, train_head: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for _, layer in iter_inflora_layers(model):
        layer.k_B[task_id].requires_grad_(True)
        layer.v_B[task_id].requires_grad_(True)
    if train_head:
        for parameter in model.heads.parameters():
            parameter.requires_grad_(True)


@torch.no_grad()
def collect_inflora_covariance(model: nn.Module, dataloader, args, task_id: int) -> None:
    model.to(args.device)
    model.eval()
    set_inflora_task(model, task_id)
    for _, layer in iter_inflora_layers(model):
        layer.clear_covariance()
    for batch_index, (images, _) in enumerate(dataloader):
        if batch_index >= args.inflora_cov_batches:
            break
        model(images.to(args.device))


def init_inflora_task_A(
    model: nn.Module,
    task_id: int,
    projections: List[Tensor | None],
) -> None:
    for index, (_, layer) in enumerate(iter_inflora_layers(model)):
        projection = projections[index] if index < len(projections) else None
        layer.init_task_A(task_id, projection=projection)


def update_inflora_gpm(
    model: nn.Module,
    args,
    projections: List[Tensor | None],
) -> List[Tensor]:
    updated: List[Tensor] = []
    for index, (_, layer) in enumerate(iter_inflora_layers(model)):
        cov = layer.current_covariance()
        layer.clear_covariance()
        if index < len(projections) and projections[index] is not None:
            cov = cov - projections[index] @ cov
        U, S, _ = torch.linalg.svd(cov, full_matrices=False)
        energy = S.square()
        if energy.sum() <= 0:
            basis = U[:, :1]
        else:
            ratio = torch.cumsum(energy / energy.sum(), dim=0)
            rank = int((ratio < args.inflora_gpm_threshold).sum().item()) + 1
            rank = max(1, min(rank, args.inflora_gpm_max_rank, U.shape[1]))
            basis = U[:, :rank]
        if index < len(projections) and projections[index] is not None:
            old_u, old_s, _ = torch.linalg.svd(projections[index], full_matrices=False)
            old_rank = int((old_s > 1e-5).sum().item())
            combined = torch.cat([old_u[:, :old_rank], basis], dim=1)
            q, _ = torch.linalg.qr(combined, mode="reduced")
            q = q[:, : args.inflora_gpm_max_rank]
            projection = q @ q.t()
        else:
            projection = basis @ basis.t()
        updated.append(projection.cpu())
    return updated


def train_inflora_task(model: nn.Module, dataloader, args, task_id: int) -> None:
    model.to(args.device)
    set_inflora_task(model, task_id)
    configure_inflora_trainable(model, task_id, train_head=args.train_head)
    model.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    for _ in range(args.epochs):
        for images, targets in dataloader:
            images = images.to(args.device)
            targets = targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), targets)
            loss.backward()
            optimizer.step()


def run_inflora(tasks, args) -> Dict[str, object]:
    print("Running InfLoRA-style baseline")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    model = create_inflora_model(args)
    projections: List[Tensor | None] = [None for _ in iter_inflora_layers(model)]
    head_states = {}
    trainable_params = None

    for task in tasks:
        task_id = int(task["task_id"])
        if args.train_head:
            reset_classifier_head(model, args)
        collect_inflora_covariance(model, task["train_loader"], args, task_id)
        init_inflora_task_A(model, task_id, projections)
        configure_inflora_trainable(model, task_id, train_head=args.train_head)
        trainable_params = trainable_parameter_count(model)
        train_inflora_task(model, task["train_loader"], args, task_id)
        head_states[task_id] = get_head_state(model)
        collect_inflora_covariance(model, task["train_loader"], args, task_id)
        projections = update_inflora_gpm(model, args, projections)
        save_method_state(
            args.output,
            "inflora",
            task_id,
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "head_state": head_states[task_id],
                "projection_ranks": [
                    int((torch.linalg.svdvals(p) > 1e-5).sum().item())
                    if p is not None else 0
                    for p in projections
                ],
            },
        )
        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            set_inflora_task(model, eval_task_id)
            load_head_state(model, head_states[eval_task_id])
            acc_matrix[task_id][eval_task_id] = evaluate(
                model, eval_task["test_loader"], args.device
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        load_head_state(model, head_states[task_id])
        set_inflora_task(model, task_id)
        print(f"  task {task_id + 1:02d}/{args.num_tasks} done")

    components_per_task = sum(layer.component_count() for _, layer in iter_inflora_layers(model))
    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": 0,
        "private_components": len(tasks) * components_per_task,
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }



def run_facade(tasks, args) -> Dict[str, object]:
    print("Running FACADE")
    set_seed(args.seed)
    acc_matrix = empty_acc_matrix(args)
    prf_matrices = empty_prf_matrices(args)
    shared_pool: Dict[str, List[Component]] = {}
    private_pool: Dict[int, List[Component]] = {}
    task_shared_pool: Dict[int, List[Component]] = {}
    candidate_pool = CandidatePool()
    alignment_records: List[Dict[str, object]] = []
    promotion_records: List[Dict[str, object]] = []
    similarity_diagnostics: List[Dict[str, object]] = []
    probe_buffer = ProbeBuffer(args.probe_buffer_size)
    head_states = {}
    trainable_params = None
    eval_model = create_model(args)
    components_per_task = lora_component_count(eval_model)

    for task in tasks:
        task_id = int(task["task_id"])
        model = create_model(args)
        trainable_params = trainable_parameter_count(model)
        train_one_task(model, task["train_loader"], args)
        head_states[task_id] = get_head_state(model)
        if not args.disable_probe_buffer:
            update_probe_buffer(
                probe_buffer,
                task["train_loader"],
                max_samples=args.probe_samples_per_task,
            )
            probe_loader = probe_buffer.loader(args.batch_size)
        else:
            probe_loader = task["train_loader"]
        signature_loader = task["train_loader"] if args.signature_source == "task" else probe_loader

        components_by_layer = extract_components_with_signatures(
            model, task_id, signature_loader, args
        )
        private_pool.setdefault(task_id, [])
        task_shared_pool.setdefault(task_id, [])
        probe_activations = {}
        if args.match_type != "parameter":
            probe_activations = collect_activations(
                model, signature_loader, args.device, args.probe_batches
            )

        for layer_name, components in components_by_layer.items():
            existing_shared = shared_pool.get(layer_name, [])
            for shared_component in existing_shared:
                shared_component.signature = component_signature(
                    shared_component,
                    probe_activations.get(layer_name),
                    match_type=args.match_type,
                )
            if not existing_shared and args.bootstrap_shared:
                for component in components:
                    shared_component = component.clone_detached()
                    shared_component.component_id = str(uuid.uuid4())
                    shared_component.usage_count = 1
                    shared_pool.setdefault(layer_name, []).append(shared_component)
                    append_unique_component(task_shared_pool[task_id], shared_component)
                continue

            new_signatures = torch.stack([component.signature for component in components])
            if existing_shared:
                shared_signatures = torch.stack(
                    [component.signature for component in existing_shared]
                )
            else:
                shared_signatures = new_signatures.new_empty(0, new_signatures.shape[1])

            shared_indices, private_indices, best_indices, best_scores = cosine_match(
                new_signatures,
                shared_signatures,
                args.threshold,
                match_type=args.match_type,
            )
            similarity_diagnostics.append(
                make_similarity_diagnostic(
                    task_id=task_id,
                    layer_name=layer_name,
                    pool_name="shared",
                    scores=best_scores,
                    matched_indices=shared_indices,
                    threshold=args.threshold,
                    has_candidates=bool(existing_shared),
                )
            )
            for index in shared_indices:
                matched_shared_index = int(best_indices[index].item())
                matched_shared = existing_shared[matched_shared_index]
                matched_shared.usage_count += 1
                append_unique_component(task_shared_pool[task_id], matched_shared)
                alignment_records.append(
                    {
                        "task_id": task_id,
                        "layer_name": layer_name,
                        "local_component_id": f"{layer_name}:{components[index].rank_index}",
                        "shared_component_id": matched_shared.component_id,
                        "similarity": float(best_scores[index].item()),
                    }
                )

            unmatched_after_shared = [components[index] for index in private_indices]
            candidate_items = candidate_pool.get(layer_name)
            for candidate in candidate_items:
                candidate.signature = component_signature(
                    candidate,
                    probe_activations.get(layer_name),
                    match_type=args.match_type,
                )
            if unmatched_after_shared and candidate_items and not args.disable_candidate_promotion:
                unmatched_signatures = torch.stack(
                    [component.signature for component in unmatched_after_shared]
                )
                candidate_signatures = torch.stack(
                    [candidate.signature for candidate in candidate_items]
                )
                candidate_shared_indices, candidate_private_indices, candidate_best_indices, candidate_best_scores = cosine_match(
                    unmatched_signatures,
                    candidate_signatures,
                    args.candidate_threshold,
                    match_type=args.match_type,
                )
                similarity_diagnostics.append(
                    make_similarity_diagnostic(
                        task_id=task_id,
                        layer_name=layer_name,
                        pool_name="candidate",
                        scores=candidate_best_scores,
                        matched_indices=candidate_shared_indices,
                        threshold=args.candidate_threshold,
                        has_candidates=True,
                    )
                )
                promoted_local_indices = set(candidate_shared_indices)
                promoted_candidates: Dict[str, Component] = {}
                for local_index in candidate_shared_indices:
                    candidate_index = int(candidate_best_indices[local_index].item())
                    candidate = candidate_items[candidate_index]
                    candidate_id = candidate.component_id or str(uuid.uuid4())
                    if candidate_id in promoted_candidates:
                        shared_atom = promoted_candidates[candidate_id]
                        shared_atom.usage_count += 1
                    else:
                        candidate_pool.remove(layer_name, candidate.component_id)
                        shared_atom = candidate.clone_detached()
                        shared_atom.component_id = candidate_id
                        shared_atom.usage_count = 2
                        shared_pool.setdefault(layer_name, []).append(shared_atom)
                        promoted_candidates[candidate_id] = shared_atom
                        remove_private_component(
                            private_pool, shared_atom.task_id, shared_atom.component_id
                        )
                        append_unique_component(task_shared_pool[shared_atom.task_id], shared_atom)
                    append_unique_component(task_shared_pool[task_id], shared_atom)
                    promotion_records.append(
                        {
                            "task_id": task_id,
                            "layer_name": layer_name,
                            "candidate_component_id": candidate.component_id,
                            "shared_component_id": shared_atom.component_id,
                            "matched_local_component_id": f"{layer_name}:{unmatched_after_shared[local_index].rank_index}",
                            "similarity": float(candidate_best_scores[local_index].item()),
                        }
                    )
                    alignment_records.append(
                        {
                            "task_id": task_id,
                            "layer_name": layer_name,
                            "local_component_id": f"{layer_name}:{unmatched_after_shared[local_index].rank_index}",
                            "shared_component_id": shared_atom.component_id,
                            "similarity": float(candidate_best_scores[local_index].item()),
                            "source": "candidate_promotion",
                        }
                    )
                for local_index in candidate_private_indices:
                    component = unmatched_after_shared[local_index]
                    private_component = component.clone_detached()
                    private_component.component_id = str(uuid.uuid4())
                    private_pool[task_id].append(private_component)
                    candidate_pool.add(private_component)
            else:
                if unmatched_after_shared:
                    if candidate_items:
                        similarity_diagnostics.append(
                            make_similarity_diagnostic(
                                task_id=task_id,
                                layer_name=layer_name,
                                pool_name="candidate",
                                scores=torch.empty(0),
                                matched_indices=[],
                                threshold=args.candidate_threshold,
                                has_candidates=False,
                            )
                        )
                    for component in unmatched_after_shared:
                        private_component = component.clone_detached()
                        private_component.component_id = str(uuid.uuid4())
                        private_pool[task_id].append(private_component)
                        candidate_pool.add(private_component)

        for eval_task in tasks[: task_id + 1]:
            eval_task_id = int(eval_task["task_id"])
            load_head_state(eval_model, head_states[eval_task_id])
            set_component_mode(
                eval_model,
                task_shared_pool.get(eval_task_id, [])
                + private_pool.get(eval_task_id, []),
            )
            acc_matrix[task_id][eval_task_id] = evaluate(
                eval_model, eval_task["test_loader"], args.device
            )
            record_prf(prf_matrices, task_id, eval_task_id)
        save_method_state(
            args.output,
            "facade",
            task_id,
            {
                "shared_pool": shared_pool,
                "private_pool": private_pool,
                "task_shared_pool": task_shared_pool,
                "candidate_pool": candidate_pool.by_layer,
                "head_states": head_states,
                "alignment_records": alignment_records,
                "promotion_records": promotion_records,
                "similarity_diagnostics": similarity_diagnostics,
                "mechanism_summary": build_facade_mechanism_summary(
                    shared_pool,
                    private_pool,
                    task_shared_pool,
                    candidate_pool,
                    alignment_records,
                    promotion_records,
                    components_per_task,
                ),
            },
        )
        print(
            f"  task {task_id + 1:02d}/{args.num_tasks} done | "
            f"shared={sum(len(v) for v in shared_pool.values())} "
            f"private={sum(len(v) for v in private_pool.values())} "
            f"candidates={len(candidate_pool)}"
        )

    mechanism_summary = build_facade_mechanism_summary(
        shared_pool,
        private_pool,
        task_shared_pool,
        candidate_pool,
        alignment_records,
        promotion_records,
        components_per_task,
    )
    return {
        "average_accuracy": average_accuracy(acc_matrix),
        "forgetting": forgetting(acc_matrix),
        "trainable_parameters": trainable_params,
        "shared_components": sum(len(v) for v in shared_pool.values()),
        "private_components": sum(len(v) for v in private_pool.values()),
        "alignment_records": alignment_records,
        "promotion_records": promotion_records,
        "similarity_diagnostics": similarity_diagnostics,
        "candidate_components": len(candidate_pool),
        "mechanism_summary": mechanism_summary,
        "accuracy_matrix": acc_matrix,
        **summarize_prf(prf_matrices),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="FACADE Split CIFAR-100 experiment")
    parser.add_argument("--dataset", choices=["cifar100", "imagenet_r", "embodied_ego", "embodied_ego_b"], default="cifar100")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--output", default="outputs/experiment_results.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-tasks", type=int, default=DEFAULT_NUM_TASKS)
    parser.add_argument("--classes-per-task", type=int, default=DEFAULT_CLASSES_PER_TASK)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--candidate-threshold", type=float, default=0.85)
    parser.add_argument(
        "--match-type",
        choices=["functional", "parameter", "random"],
        default="functional",
    )
    parser.add_argument(
        "--signature-source",
        choices=["probe", "task"],
        default="probe",
    )
    parser.add_argument("--disable-candidate-promotion", action="store_true")
    parser.add_argument("--disable-probe-buffer", action="store_true")
    parser.add_argument("--probe-batches", type=int, default=2)
    parser.add_argument("--probe-buffer-size", type=int, default=200)
    parser.add_argument("--probe-samples-per-task", type=int, default=20)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--max-test-per-class", type=int, default=None)
    parser.add_argument("--segment-level-voting", action="store_true")
    parser.add_argument("--methods", nargs="+", default=["baseline_a", "baseline_b", "facade"])
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--train-head", action="store_true")
    parser.add_argument(
        "--no-save-states",
        action="store_true",
        help="do not write per-task .pt checkpoints (metrics are still computed in memory)",
    )
    parser.add_argument("--freeze-head", action="store_true")
    parser.add_argument("--bootstrap-shared", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--l2p-pool-size", type=int, default=10)
    parser.add_argument("--l2p-prompt-length", type=int, default=10)
    parser.add_argument("--l2p-top-k", type=int, default=4)
    parser.add_argument("--l2p-pull-coeff", type=float, default=1.0)
    parser.add_argument("--dualprompt-global-length", type=int, default=5)
    parser.add_argument("--dualprompt-expert-length", type=int, default=5)
    parser.add_argument("--inflora-cov-batches", type=int, default=4)
    parser.add_argument("--inflora-gpm-threshold", type=float, default=0.95)
    parser.add_argument("--inflora-gpm-max-rank", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    global SAVE_STATES
    args = parse_args()
    SAVE_STATES = not args.no_save_states
    set_seed(args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print(f"Building {args.dataset} task-incremental tasks")
    tasks = build_task_stream(args)
    results = {
        "config": vars(args),
        "dataset": args.dataset,
        "num_tasks": args.num_tasks,
        "classes_per_task": args.classes_per_task,
        "model": "torchvision ViT-B/16",
        "pretrained": not args.no_pretrained,
        "results": {},
    }

    methods = set(args.methods)
    if "linear_probe" in methods:
        results["results"]["linear_probe"] = run_linear_probe(tasks, args)
    if "baseline_a" in methods:
        results["results"]["baseline_a"] = run_baseline_a(tasks, args)
    if "baseline_b" in methods:
        results["results"]["baseline_b"] = run_baseline_b(tasks, args)
    if "dual_lora" in methods:
        results["results"]["dual_lora"] = run_dual_lora(tasks, args)
    if "l2p" in methods:
        results["results"]["l2p"] = run_l2p(tasks, args)
    if "dualprompt" in methods:
        results["results"]["dualprompt"] = run_dualprompt(tasks, args)
    if "inflora" in methods:
        results["results"]["inflora"] = run_inflora(tasks, args)
    if "facade" in methods:
        results["results"]["facade"] = run_facade(tasks, args)

    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nSummary")
    for name, metrics in results["results"].items():
        print(
            f"{name}: avg_acc={metrics['average_accuracy']:.4f}, "
            f"precision={metrics['average_precision']:.4f}, "
            f"recall={metrics['average_recall']:.4f}, "
            f"f1={metrics['average_f1']:.4f}, "
            f"forgetting={metrics['forgetting']:.4f}, "
            f"trainable={metrics['trainable_parameters']}, "
            f"shared={metrics['shared_components']}, "
            f"private={metrics['private_components']}"
        )
        if name == "facade":
            mechanism = metrics.get("mechanism_summary", {})
            print(
                f"  promotions={len(metrics.get('promotion_records', []))}, "
                f"alignments={len(metrics.get('alignment_records', []))}, "
                f"candidates={metrics.get('candidate_components', 0)}"
            )
            print(
                f"  reused_shared={mechanism.get('num_reused_shared_atoms', 0)}, "
                f"usage_max={mechanism.get('shared_usage_max', 0)}, "
                f"mem_ratio={mechanism.get('memory_ratio_vs_independent_inference', float('nan')):.4f}"
            )
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
