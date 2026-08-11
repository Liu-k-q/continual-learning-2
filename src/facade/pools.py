"""Shared and private component pools for FACADE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import uuid

import torch
from torch import Tensor

from .components import FACADEComponent


@dataclass
class PoolItem:
    """One shared or private memory item."""

    item_id: str
    component: FACADEComponent
    task_id: int
    usage_count: int = 1

    @property
    def layer_name(self) -> str:
        return self.component.layer_name

    @property
    def signature(self) -> Tensor:
        if self.component.signature is None:
            raise ValueError("PoolItem component does not have a signature.")
        return self.component.signature


@dataclass
class AlignmentRecord:
    """A task-local component reusing an existing shared atom."""

    task_id: int
    layer_name: str
    local_component_id: str
    shared_component_id: str
    similarity: float


class SharedPool:
    """Storage for reusable shared LoRA rank components.

    Matched new components do not create new shared atoms. They only create an
    alignment record and increment the matched atom's usage count.
    """

    def __init__(self) -> None:
        self._items_by_layer: Dict[str, List[PoolItem]] = {}
        self.alignment_records: List[AlignmentRecord] = []

    def append(self, component: FACADEComponent, task_id: int) -> PoolItem:
        if component.signature is None:
            raise ValueError("Cannot append component without a signature.")
        item = PoolItem(
            item_id=str(uuid.uuid4()),
            component=component.clone_detached(),
            task_id=task_id,
        )
        self._items_by_layer.setdefault(component.layer_name, []).append(item)
        return item

    def record_usage(
        self,
        layer_name: str,
        shared_index: int,
        task_id: int,
        local_component_id: str,
        similarity: float,
    ) -> PoolItem:
        """Record that a task component reuses an existing shared atom."""

        items = self._items_by_layer.get(layer_name, [])
        if shared_index < 0 or shared_index >= len(items):
            raise IndexError(
                f"shared_index {shared_index} is out of range for layer {layer_name!r}."
            )
        item = items[shared_index]
        item.usage_count += 1
        self.alignment_records.append(
            AlignmentRecord(
                task_id=task_id,
                layer_name=layer_name,
                local_component_id=local_component_id,
                shared_component_id=item.item_id,
                similarity=float(similarity),
            )
        )
        return item

    def get_by_layer(self, layer_name: str) -> List[PoolItem]:
        return list(self._items_by_layer.get(layer_name, []))

    def signatures_by_layer(
        self,
        layer_name: str,
        device: torch.device | None = None,
    ) -> Tensor:
        items = self.get_by_layer(layer_name)
        if not items:
            return torch.empty(0, 0, device=device)

        signatures = [item.signature for item in items]
        if device is not None:
            signatures = [signature.to(device) for signature in signatures]
        return torch.stack(signatures, dim=0)

    def __len__(self) -> int:
        return sum(len(items) for items in self._items_by_layer.values())


class PrivatePool:
    """Append-only storage for task-specific LoRA rank components."""

    def __init__(self) -> None:
        self._items_by_task: Dict[int, List[PoolItem]] = {}

    def append_many(
        self,
        task_id: int,
        components: List[FACADEComponent],
    ) -> List[PoolItem]:
        items = []
        for component in components:
            if component.signature is None:
                raise ValueError("Cannot append component without a signature.")
            item = PoolItem(
                item_id=str(uuid.uuid4()),
                component=component.clone_detached(),
                task_id=task_id,
            )
            self._items_by_task.setdefault(task_id, []).append(item)
            items.append(item)
        return items

    def get_task_components(self, task_id: int) -> List[FACADEComponent]:
        return [item.component for item in self._items_by_task.get(task_id, [])]

    def __len__(self) -> int:
        return sum(len(items) for items in self._items_by_task.values())
