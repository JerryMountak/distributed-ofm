"""Quantization-aware training: straight-through fake quantization (requires torch).

Not imported by __init__ so the edge runtime stays torch-free:
    from distributed_ofm.edge.quantization.fake_quant import FakeQuantize
Mirrors uniform.py exactly (float16-rounded scale / zero-point, round-half-even).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .spec import MIN_SCALE, SUPPORTED_BITS, QuantSpec


def fake_quantize(x: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """Quantize-dequantize along the last dim; gradient is identity w.r.t. x (STE)."""
    with torch.no_grad():
        xd = x.detach().float()
        if spec.symmetric:
            scale = (xd.abs().amax(-1, keepdim=True) / spec.qmax).clamp_min(MIN_SCALE).half().float()
            deq = torch.round(xd / scale).clamp(-spec.qmax, spec.qmax) * scale
        else:
            lo = xd.amin(-1, keepdim=True)
            hi = xd.amax(-1, keepdim=True)
            scale = ((hi - lo) / (spec.levels - 1)).clamp_min(MIN_SCALE).half().float()
            lo = lo.half().float()
            deq = torch.round((xd - lo) / scale).clamp(0, spec.levels - 1) * scale + lo
    return x + (deq.to(x.dtype) - x).detach()


class FakeQuantize(nn.Module):
    """Drop-in module. The spec can be overridden per call so the training loop can
    sample a bit-width per step (e.g. from {8, 4, 2}); spec=None and no default = identity."""

    def __init__(self, spec: QuantSpec | None = None):
        super().__init__()
        self.spec = spec

    def forward(self, x: torch.Tensor, spec: QuantSpec | None = None) -> torch.Tensor:
        spec = spec or self.spec
        return x if spec is None else fake_quantize(x, spec)


def quantization_spec_for_forward(
    *,
    training: bool,
    quantization_aware: bool,
    quantization_bits: int | None,
) -> QuantSpec | None:
    if training:
        if not quantization_aware:
            return None
        index = int(torch.randint(len(SUPPORTED_BITS), ()).item())
        return QuantSpec(SUPPORTED_BITS[index])
    return None if quantization_bits is None else QuantSpec(quantization_bits)


class FakeQuantChannel:
    """Replay-only fake link that records logical wire bytes without serializing."""

    def __init__(self) -> None:
        self.bytes_by_prefix: dict[int, int] = {}

    def transmit(
        self,
        prefix: torch.Tensor,
        spec: QuantSpec,
        *,
        item_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if prefix.ndim == 0 or prefix.shape[-1] < 1:
            raise ValueError("prefix must have a non-empty last axis")
        if item_mask is None:
            item_count = math.prod(prefix.shape[:-1])
        else:
            if item_mask.shape != prefix.shape[:-1]:
                raise ValueError(
                    f"item_mask must have shape {tuple(prefix.shape[:-1])}, "
                    f"got {tuple(item_mask.shape)}"
                )
            item_count = int(item_mask.to(dtype=torch.bool).sum().item())

        prefix_dim = prefix.shape[-1]
        self.bytes_by_prefix[prefix_dim] = (
            self.bytes_by_prefix.get(prefix_dim, 0)
            + item_count * spec.wire_bytes(prefix_dim)
        )
        return fake_quantize(prefix, spec)
