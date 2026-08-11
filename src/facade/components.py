"""Component records used by FACADE memory modules."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor


@dataclass
class FACADEComponent:
    """A single LoRA rank component plus FACADE metadata.

    The component represents ``b_i a_i^T`` from one LoRA layer. ``A`` and ``B``
    are stored as one-dimensional tensors so functional signature extraction can
    apply the component without materializing the full outer-product matrix.
    """

    layer_name: str
    rank_index: int
    A: Tensor
    B: Tensor
    scaling: float
    task_id: int | None = None
    signature: Tensor | None = None

    def apply(self, x: Tensor) -> Tensor:
        """Apply this rank-one LoRA component to layer inputs."""

        hidden = torch.matmul(x, self.A)
        return self.scaling * hidden.unsqueeze(-1) * self.B

    def clone_detached(self) -> "FACADEComponent":
        """Return a detached clone suitable for append-only memory storage."""

        signature = None
        if self.signature is not None:
            signature = self.signature.detach().clone()
        return replace(
            self,
            A=self.A.detach().clone(),
            B=self.B.detach().clone(),
            signature=signature,
        )

