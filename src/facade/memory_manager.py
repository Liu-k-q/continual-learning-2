"""FACADE shared/private decomposition and memory updates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch
from torch import Tensor, nn

from src.lora import LoRALayer

from .alignment import AlignmentResult, FunctionalAligner
from .components import FACADEComponent
from .pools import PrivatePool, SharedPool
from .signature import FunctionalSignatureExtractor


@dataclass
class DecompositionResult:
    """Output of one FACADE decomposition step."""

    shared_components: List[FACADEComponent]
    private_components: List[FACADEComponent]
    alignments: Dict[str, AlignmentResult]


class FACADEMemoryManager:
    """Extract, align, and append temporary LoRA components to memory pools."""

    def __init__(
        self,
        shared_pool: SharedPool | None = None,
        private_pool: PrivatePool | None = None,
        aligner: FunctionalAligner | None = None,
        signature_extractor: FunctionalSignatureExtractor | None = None,
        threshold: float = 0.85,
        probe_batches: int = 4,
        bootstrap_shared: bool = True,
    ) -> None:
        self.shared_pool = shared_pool or SharedPool()
        self.private_pool = private_pool or PrivatePool()
        self.aligner = aligner or FunctionalAligner()
        self.signature_extractor = signature_extractor or FunctionalSignatureExtractor()
        self.threshold = float(threshold)
        self.probe_batches = int(probe_batches)
        self.bootstrap_shared = bool(bootstrap_shared)

    def decompose_and_update(
        self,
        task_id: int,
        temporary_lora: nn.Module,
        dataloader,
    ) -> DecompositionResult:
        """Decompose a trained temporary LoRA into shared/private components.

        Matched components reuse existing shared atoms and are not appended to
        the shared pool. Unmatched components are appended to the current task's
        private pool. Historical private components are never modified.
        """

        components = self.extract_components(temporary_lora, task_id)
        if not components:
            return DecompositionResult([], [], {})

        activations = self.collect_activations(temporary_lora, dataloader)
        for component in components:
            layer_activations = activations.get(component.layer_name)
            if layer_activations is None:
                raise ValueError(
                    f"No activations were collected for layer {component.layer_name!r}."
                )
            self.signature_extractor.attach(component, layer_activations)

        shared_components: List[FACADEComponent] = []
        used_shared_ids: set[str] = set()
        private_components: List[FACADEComponent] = []
        alignments: Dict[str, AlignmentResult] = {}

        for layer_name, layer_components in self._group_by_layer(components).items():
            shared_items = self.shared_pool.get_by_layer(layer_name)
            layer_shared_signatures = self.shared_pool.signatures_by_layer(
                layer_name, device=layer_components[0].signature.device
            )

            if layer_shared_signatures.numel() == 0 and self.bootstrap_shared:
                for component in layer_components:
                    item = self.shared_pool.append(component, task_id)
                    if item.item_id not in used_shared_ids:
                        shared_components.append(item.component)
                        used_shared_ids.add(item.item_id)
                continue

            new_signatures = torch.stack(
                [component.signature for component in layer_components], dim=0
            )
            if layer_shared_signatures.numel() == 0:
                layer_shared_signatures = new_signatures.new_empty(
                    0, new_signatures.shape[1]
                )

            alignment = self.aligner.match(
                new_signatures,
                layer_shared_signatures,
                self.threshold,
            )
            alignments[layer_name] = alignment

            shared_index_set = set(alignment.shared_indices.detach().cpu().tolist())
            for index, component in enumerate(layer_components):
                if index in shared_index_set:
                    matched_shared_index = int(alignment.best_shared_indices[index].item())
                    matched_score = float(alignment.best_scores[index].item())
                    item = self.shared_pool.record_usage(
                        layer_name=layer_name,
                        shared_index=matched_shared_index,
                        task_id=task_id,
                        local_component_id=f"{layer_name}:{component.rank_index}",
                        similarity=matched_score,
                    )
                    if item.item_id not in used_shared_ids:
                        shared_components.append(item.component)
                        used_shared_ids.add(item.item_id)
                else:
                    private_components.append(component)

        self.private_pool.append_many(task_id, private_components)

        return DecompositionResult(
            shared_components=shared_components,
            private_components=private_components,
            alignments=alignments,
        )

    def extract_components(
        self,
        temporary_lora: nn.Module,
        task_id: int,
    ) -> List[FACADEComponent]:
        """Extract all rank components from every ``LoRALayer``."""

        components: List[FACADEComponent] = []
        for layer_name, layer in self._iter_lora_layers(temporary_lora):
            for rank_index, component in enumerate(layer.get_components()):
                components.append(
                    FACADEComponent(
                        layer_name=layer_name,
                        rank_index=rank_index,
                        A=component["A"],
                        B=component["B"],
                        scaling=layer.scaling,
                        task_id=task_id,
                    )
                )
        return components

    def collect_activations(
        self,
        temporary_lora: nn.Module,
        dataloader,
    ) -> Dict[str, Tensor]:
        """Collect LoRA layer input activations from probe batches."""

        layer_modules = dict(self._iter_lora_layers(temporary_lora))
        if not layer_modules:
            return {}

        activation_chunks: Dict[str, List[Tensor]] = defaultdict(list)
        handles = []
        device = self._module_device(temporary_lora)

        def make_hook(layer_name: str):
            def hook(_module: nn.Module, inputs: Tuple[Tensor, ...]) -> None:
                if not inputs:
                    return
                activation_chunks[layer_name].append(inputs[0].detach().cpu())

            return hook

        for layer_name, layer in layer_modules.items():
            handles.append(layer.register_forward_pre_hook(make_hook(layer_name)))

        was_training = temporary_lora.training
        temporary_lora.eval()
        try:
            with torch.no_grad():
                for batch_index, batch in enumerate(dataloader):
                    if batch_index >= self.probe_batches:
                        break
                    inputs = self._batch_to_input(batch).to(device)
                    temporary_lora(inputs)
        finally:
            for handle in handles:
                handle.remove()
            temporary_lora.train(was_training)

        return {
            layer_name: torch.cat(chunks, dim=0)
            for layer_name, chunks in activation_chunks.items()
            if chunks
        }

    @staticmethod
    def _iter_lora_layers(module: nn.Module) -> Iterable[Tuple[str, LoRALayer]]:
        for name, child in module.named_modules():
            if isinstance(child, LoRALayer):
                yield name or "lora", child

    @staticmethod
    def _batch_to_input(batch) -> Tensor:
        if isinstance(batch, Tensor):
            return batch
        if isinstance(batch, (tuple, list)):
            return batch[0]
        if isinstance(batch, dict):
            for key in ("x", "input", "inputs", "image", "images"):
                if key in batch:
                    return batch[key]
        raise TypeError(
            "Dataloader batches must be a Tensor, a tuple/list with input first, "
            "or a dict containing one of: x, input, inputs, image, images."
        )

    @staticmethod
    def _module_device(module: nn.Module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @staticmethod
    def _group_by_layer(
        components: List[FACADEComponent],
    ) -> Dict[str, List[FACADEComponent]]:
        grouped: Dict[str, List[FACADEComponent]] = defaultdict(list)
        for component in components:
            grouped[component.layer_name].append(component)
        return dict(grouped)
