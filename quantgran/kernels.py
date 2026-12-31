"""Reference modules for the opt-in Triton planner. No GPU dependency at import."""
from __future__ import annotations

import torch
from torch import nn

from .errors import InvalidInputError


class RotaryQK(nn.Module):
    """Apply half-split rotary embeddings to [batch, heads, sequence, width] Q and K.

    Cosine and sine tables both have shape [batch, sequence, width].
    Q and K may have different head counts.
    """

    def forward(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0]
                or q.shape[2:] != k.shape[2:] or q.shape[-1] % 2
                or cos.shape != (q.shape[0], *q.shape[2:]) or sin.shape != cos.shape):
            raise InvalidInputError("Expected matching rotary Q/K and full-width cosine/sine tables")

        def rotate(x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return x * cos[:, None] + torch.cat((-b, a), dim=-1) * sin[:, None]

        return rotate(q), rotate(k)


class TopKRouter(nn.Module):
    """Select up to eight experts per token and renormalize over their logits.

    Use finite floating logits. Ties prefer the smaller expert index.
    """

    def __init__(self, k: int = 2):
        super().__init__()
        if type(k) is not int or not 1 <= k <= 8:
            raise InvalidInputError("Expected between one and eight active experts")
        self.k = k

    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.ndim < 1 or logits.shape[-1] < self.k or not logits.is_floating_point():
            raise InvalidInputError("Expected floating logits with enough experts")
        scores = logits.float()
        chosen, indices = [], []
        for _ in range(self.k):
            value, index = scores.max(-1, keepdim=True)
            chosen.append(value)
            indices.append(index)
            scores = scores.scatter(-1, index, -torch.inf)
        return torch.cat(chosen, -1).softmax(-1), torch.cat(indices, -1)
