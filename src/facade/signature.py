"""Functional signature extraction for LoRA rank components."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


from .components import FACADEComponent


class FunctionalSignatureExtractor:
    """Extract mean/std response functional embeddings.

    For a component ``c_i`` and probe activations ``x``, the signature is the
    normalized concatenation of response mean and response standard deviation.
    """

    def __init__(self, normalize: bool = True) -> None:
        self.normalize = normalize

    def compute(self, component: FACADEComponent, activations: Tensor) -> Tensor:
        """Compute one functional embedding for one component."""

        if activations.shape[-1] != component.A.shape[0]:
            raise ValueError(
                "Activation feature dimension must match component A, got "
                f"{activations.shape[-1]} and {component.A.shape[0]}."
            )

        response = component.apply(activations)
        flattened = response.reshape(-1, response.shape[-1])
        signature = torch.cat(
            [
                flattened.mean(dim=0),
                flattened.std(dim=0, unbiased=False),
            ],
            dim=0,
        )
        if self.normalize:
            signature = F.normalize(signature, p=2, dim=0)
        return signature

    def attach(
        self,
        component: FACADEComponent,
        activations: Tensor,
    ) -> FACADEComponent:
        """Compute and attach a signature to ``component`` in place."""

        component.signature = self.compute(component, activations)
        return component
