"""Functional alignment for FACADE rank components.

The MVP aligner matches new LoRA component signatures to existing shared
signatures using cosine similarity and a fixed threshold. It intentionally does
not implement optimal transport or global assignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class AlignmentResult:
    """Result of matching new signatures against shared signatures.

    Attributes:
        best_shared_indices: For each new component, the index of its best
            matching shared component. Uses -1 when no shared signatures exist.
        best_scores: Best cosine similarity score for each new component.
            Uses NaN when no shared signatures exist.
        shared_indices: Indices of new components whose best score is greater
            than or equal to the threshold.
        private_indices: Indices of new components whose best score is below
            the threshold, or all new indices when the shared pool is empty.
        similarity_matrix: Full cosine similarity matrix with shape [N, M].
    """

    best_shared_indices: Tensor
    best_scores: Tensor
    shared_indices: Tensor
    private_indices: Tensor
    similarity_matrix: Tensor


class FunctionalAligner:
    """Cosine-threshold functional aligner.

    Inputs follow the FACADE MVP convention:

        new_signatures: [N, D]
        shared_signatures: [M, D]

    Each new signature is matched independently to its highest-similarity
    shared signature. If the score passes ``threshold``, that new component is
    considered shared-like; otherwise it is treated as private.
    """

    def match(
        self,
        new_signatures: Tensor,
        shared_signatures: Tensor,
        threshold: float,
    ) -> AlignmentResult:
        """Match new component signatures to shared component signatures."""

        self._validate_inputs(new_signatures, shared_signatures, threshold)

        num_new = new_signatures.shape[0]
        num_shared = shared_signatures.shape[0]
        device = new_signatures.device

        if num_shared == 0:
            best_shared_indices = torch.full(
                (num_new,), -1, dtype=torch.long, device=device
            )
            best_scores = torch.full(
                (num_new,), math.nan, dtype=new_signatures.dtype, device=device
            )
            shared_indices = torch.empty(0, dtype=torch.long, device=device)
            private_indices = torch.arange(num_new, dtype=torch.long, device=device)
            similarity_matrix = new_signatures.new_empty(num_new, 0)
            return AlignmentResult(
                best_shared_indices=best_shared_indices,
                best_scores=best_scores,
                shared_indices=shared_indices,
                private_indices=private_indices,
                similarity_matrix=similarity_matrix,
            )

        similarity_matrix = self.cosine_similarity_matrix(
            new_signatures, shared_signatures
        )
        best_scores, best_shared_indices = similarity_matrix.max(dim=1)
        shared_mask = best_scores >= threshold

        return AlignmentResult(
            best_shared_indices=best_shared_indices,
            best_scores=best_scores,
            shared_indices=shared_mask.nonzero(as_tuple=False).flatten(),
            private_indices=(~shared_mask).nonzero(as_tuple=False).flatten(),
            similarity_matrix=similarity_matrix,
        )

    @staticmethod
    def cosine_similarity_matrix(
        new_signatures: Tensor,
        shared_signatures: Tensor,
    ) -> Tensor:
        """Return pairwise cosine similarity with shape [N, M]."""

        new_normalized = F.normalize(new_signatures, p=2, dim=1)
        shared_normalized = F.normalize(shared_signatures, p=2, dim=1)
        return new_normalized @ shared_normalized.t()

    @staticmethod
    def _validate_inputs(
        new_signatures: Tensor,
        shared_signatures: Tensor,
        threshold: float,
    ) -> None:
        if new_signatures.ndim != 2:
            raise ValueError(
                f"new_signatures must have shape [N, D], got "
                f"{tuple(new_signatures.shape)}."
            )
        if shared_signatures.ndim != 2:
            raise ValueError(
                f"shared_signatures must have shape [M, D], got "
                f"{tuple(shared_signatures.shape)}."
            )
        if new_signatures.shape[1] != shared_signatures.shape[1]:
            raise ValueError(
                "new_signatures and shared_signatures must have the same "
                f"embedding dimension, got {new_signatures.shape[1]} and "
                f"{shared_signatures.shape[1]}."
            )
        if new_signatures.device != shared_signatures.device:
            raise ValueError(
                "new_signatures and shared_signatures must be on the same device."
            )
        if not isinstance(threshold, (float, int)):
            raise TypeError("threshold must be a float.")

