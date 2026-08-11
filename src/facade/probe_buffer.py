"""Train-only FIFO probe buffer for functional signatures."""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor


class ProbeBuffer:
    """A fixed-size FIFO buffer of observed training samples."""

    def __init__(self, max_size: int = 200) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive.")
        self.max_size = int(max_size)
        self._samples: List[Tensor] = []

    def add(self, samples: Tensor) -> None:
        """Append samples and evict oldest entries when full."""

        samples = samples.detach().cpu()
        for sample in samples:
            self._samples.append(sample.clone())
        overflow = len(self._samples) - self.max_size
        if overflow > 0:
            del self._samples[:overflow]

    def sample(self) -> Tensor:
        """Return all buffered samples as one tensor."""

        if not self._samples:
            raise ValueError("ProbeBuffer is empty.")
        return torch.stack(self._samples, dim=0)

    def __len__(self) -> int:
        return len(self._samples)

