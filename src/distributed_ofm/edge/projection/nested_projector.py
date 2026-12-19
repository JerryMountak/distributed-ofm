from __future__ import annotations

import torch
from torch import nn


def _require_int(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")


class NestedProjector(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        _require_int("d_in", d_in)
        _require_int("d_out", d_out)
        if d_in <= 0 or d_out <= 0:
            raise ValueError(f"embedding dimensions must be positive, got d_in={d_in}, d_out={d_out}")

        self.d_in = d_in
        self.d_out = d_out
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 2 * d_out),
            nn.GELU(),
            nn.Linear(2 * d_out, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full-width projection of the last dimension."""
        if x.ndim == 0 or x.shape[-1] != self.d_in:
            raise ValueError(f"expected input with last dimension {self.d_in}, got shape {tuple(x.shape)}")
        
        return self.net(x)

