"""Continuous action-chunk head used by the OpenVLA-OFT-lite runs."""

from __future__ import annotations

import torch
from torch import nn


class ActionChunkHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        chunk_size: int,
        action_dim: int = 7,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.extra_dim = int(extra_dim)
        in_dim = self.hidden_size + self.extra_dim
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.chunk_size * self.action_dim),
        )

    def forward(self, hidden: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        if self.extra_dim:
            if extra is None:
                extra = hidden.new_zeros(hidden.shape[0], self.extra_dim)
            hidden = torch.cat([hidden, extra], dim=-1)
        return self.proj(hidden).view(-1, self.chunk_size, self.action_dim)
