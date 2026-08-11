"""LoRA layers used by the FACADE MVP.

This module implements a residual LoRA adapter:

    y = x + scaling * B(Ax)

where A has shape [rank, in_features] and B has shape
[out_features, rank]. Each rank component is exposed as the pair
(B[:, i], A[i, :]), representing the rank-one update b_i a_i^T.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LoRALayer(nn.Module):
    """Residual LoRA adapter with separately accessible rank components.

    The module follows the input convention of ``torch.nn.Linear``: the last
    dimension of ``x`` must be ``in_features`` and any number of leading
    dimensions is supported. Because this layer computes ``x + delta_x``, the
    residual addition requires the input feature size to match ``out_features``.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each LoRA output sample.
        rank: Low-rank dimension.
        alpha: LoRA scaling numerator. The effective scaling is alpha / rank.
    """

    in_features: int
    out_features: int
    rank: int
    alpha: float
    scaling: float

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        if in_features <= 0:
            raise ValueError("in_features must be positive.")
        if out_features <= 0:
            raise ValueError("out_features must be positive.")
        if rank <= 0:
            raise ValueError("rank must be positive.")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        self.A = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.B = nn.Parameter(torch.empty(self.out_features, self.rank))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize LoRA parameters using the common LoRA convention."""

        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x: Tensor) -> Tensor:
        """Return ``x + scaling * B(Ax)``.

        The implementation uses ``F.linear`` so it supports the same batched
        tensor shapes as ``nn.Linear``.
        """

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected input last dimension {self.in_features}, "
                f"got {x.shape[-1]}."
            )
        if x.shape[-1] != self.out_features:
            raise ValueError(
                "Residual LoRA forward requires input last dimension to match "
                f"out_features ({self.out_features}), got {x.shape[-1]}."
            )

        hidden = F.linear(x, self.A)
        delta = F.linear(hidden, self.B)
        return x + self.scaling * delta

    def get_components(self) -> List[Dict[str, Tensor]]:
        """Return every rank-one component as ``{"B": b_i, "A": a_i}``.

        Returned tensors are views into the underlying LoRA parameters. This is
        intentional: downstream functional signature extraction can inspect the
        live component values without copying the whole low-rank update.
        """

        return [
            {
                "B": self.B[:, index],
                "A": self.A[index, :],
            }
            for index in range(self.rank)
        ]

    def freeze(self) -> None:
        """Freeze LoRA parameters."""

        self.A.requires_grad_(False)
        self.B.requires_grad_(False)

    def unfreeze(self) -> None:
        """Unfreeze LoRA parameters."""

        self.A.requires_grad_(True)
        self.B.requires_grad_(True)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling}"
        )

