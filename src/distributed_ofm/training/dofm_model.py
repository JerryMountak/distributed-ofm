"""Edge projector and cloud fusion (the model the runtime uses).

Edge side, per (service, modality) item: frozen-encoder features -> modality
projector -> shared nested projector (256 values, prefixes nested) -> prefix of
the chosen length -> quantization (8/4/2 bits, or raw float32). Only the edge
runs this; `encode` is what an edge node calls.

Cloud side: zero-padded prefixes x [B, S, 3, 256] with an availability mask and
item ages (in units of Tr) -> age offset -> per-feature gate over modalities ->
the unified head (anomaly class, detection, root-cause service). The service
axis is kept. Absent items are masked; an all-absent service is a zero vector.
"""

from __future__ import annotations

import torch
from torch import nn

from distributed_ofm.cloud.heads.unified_head import MultiTaskLoss, UnifiedTaskHead
from distributed_ofm.edge.projection.nested_projector import NestedProjector
from distributed_ofm.edge.quantization.fake_quant import fake_quantize
from distributed_ofm.edge.quantization.spec import QuantSpec

MODALITIES = ("metric", "log", "trace")
DIM = 256
LENGTHS = (8, 16, 32, 64, 128, 256)
BITS = (2, 4, 8, 32)  # 32 = raw float32


def _modality_projector(width: int, dim: int, dropout: float, trace: bool) -> nn.Module:
    if trace:
        return nn.Sequential(nn.Linear(width, dim), nn.GELU(), nn.Dropout(dropout),
                             nn.Linear(dim, dim), nn.LayerNorm(dim))
    return nn.Sequential(nn.Linear(width, dim), nn.LayerNorm(dim))


class DofmModel(nn.Module):
    def __init__(self, input_dims: dict[str, int], n_classes: int, normal_idx: int = 0,
                 dim: int = DIM, dropout: float = 0.1):
        super().__init__()
        if tuple(input_dims) != MODALITIES:
            raise ValueError(f"input_dims must be ordered as {MODALITIES}")
        self.input_dims, self.n_classes, self.normal_idx, self.dim = dict(input_dims), n_classes, normal_idx, dim
        self.projectors = nn.ModuleDict({m: _modality_projector(w, dim, dropout, m == "trace")
                                         for m, w in input_dims.items()})
        self.nested = NestedProjector(dim, dim)
        k = len(MODALITIES)
        self.age_offset = nn.Parameter(torch.zeros(k, dim))
        self.gate = nn.Sequential(nn.Linear(k * dim, k * dim), nn.GELU(), nn.Linear(k * dim, k * dim))
        self.head = UnifiedTaskHead(dim, n_classes, normal_idx, dropout=dropout)

    # --- edge ---
    def encode(self, modality: str, features: torch.Tensor) -> torch.Tensor:
        """Full 256-value projection; the edge sends a prefix of it."""
        return self.nested(self.projectors[modality](features))

    def encode_all(self, packed: torch.Tensor) -> torch.Tensor:
        """Packed cache features [..., metric|log|trace] -> [..., 3, dim]."""
        parts, start = [], 0
        for m, width in self.input_dims.items():
            parts.append(self.encode(m, packed[..., start:start + width]))
            start += width
        return torch.stack(parts, dim=-2)

    # --- cloud ---
    def diagnose(self, z: torch.Tensor, available: torch.Tensor, age: torch.Tensor,
                 service_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """z [B,S,3,dim] zero-padded received prefixes; available [B,S,3] bool; age [B,S,3] in Tr."""
        present = available & service_mask.unsqueeze(-1)
        mask = present.unsqueeze(-1)
        z = (z + age.unsqueeze(-1) * self.age_offset) * mask
        logits = self.gate(z.flatten(-2)).view_as(z)
        weights = torch.softmax(logits.masked_fill(~mask, -1e4), dim=-2)
        fused = (weights * z).sum(dim=-2) * present.any(-1, keepdim=True)
        return self.head(fused.unsqueeze(-2), service_mask=service_mask)


def transmit(z: torch.Tensor, length: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """What the cloud reconstructs: per item, the first `length` values at `bits`, zero-padded.

    z [..., dim]; length and bits have z.shape[:-1]. Gradients pass straight through.
    """
    out = torch.zeros_like(z)
    for n in LENGTHS:
        for b in BITS:
            sel = (length == n) & (bits == b)
            if bool(sel.any()):
                prefix = z[sel][:, :n]
                out[sel] = torch.nn.functional.pad(prefix if b == 32 else fake_quantize(prefix, QuantSpec(b)),
                                                   (0, z.shape[-1] - n))
    return out


def loss_fn(n_classes: int, normal_idx: int, class_weight: torch.Tensor | None) -> MultiTaskLoss:
    return MultiTaskLoss(lambda_cls=1.0, lambda_rca=1.0, lambda_det=0.3, normal_idx=normal_idx,
                         class_weight=class_weight)
