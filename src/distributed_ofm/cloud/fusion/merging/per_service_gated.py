import torch
from torch import nn


class PerServiceGatedFusion(nn.Module):
    """Per-service gated fusion over raw (unaligned) modality nodes.

    Each modality is projected to `dim`, then a per-feature softmax gate over the
    K modalities merges them into one (B, S, dim) node. By default, the trace
    projector is a 2-layer MLP with its own param group (``trace_parameters()``).
    Set ``project_trace=False`` when trace embeddings are already projected.

    ``present`` (B, S, K) bool marks which modalities carry signal per unit,
    covering both validity and train-time modality dropout. Absent modalities
    are zeroed after projection and their gate logits masked with -1e4 (not
    -inf, so an all-absent unit yields a zero vector instead of NaN).

    With one modality the module reduces to the projector (the metric-only
    control arm).
    """

    MODALITY_ORDER = ("metric", "log", "trace")

    def __init__(
        self,
        dims: dict,
        dim: int = 256,
        active_modalities=MODALITY_ORDER,
        dropout: float = 0.1,
        project_trace: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.modalities = [m for m in self.MODALITY_ORDER if m in active_modalities]
        if not self.modalities:
            raise ValueError(f"need >=1 active modality, got {active_modalities}")
        self.K = len(self.modalities)
        if "trace" in self.modalities and not project_trace and dims["trace"] != dim:
            raise ValueError(
                f"trace width must equal fusion dim={dim} when project_trace=False, "
                f"got {dims['trace']}"
            )

        def _projector(m: str) -> nn.Module:
            if m == "trace":
                if not project_trace:
                    return nn.Identity()
                return nn.Sequential(
                    nn.Linear(dims[m], dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim, dim),
                    nn.LayerNorm(dim),
                )
            return nn.Sequential(nn.Linear(dims[m], dim), nn.LayerNorm(dim))

        self.projectors = nn.ModuleDict({m: _projector(m) for m in self.modalities})
        self.gate = (
            nn.Sequential(
                nn.Linear(self.K * dim, self.K * dim),
                nn.GELU(),
                nn.Linear(self.K * dim, self.K * dim),  # one logit per (modality, feature)
            )
            if self.K > 1
            else None
        )

    def trace_parameters(self) -> list:
        return list(self.projectors["trace"].parameters()) if "trace" in self.projectors else []

    def forward(self, feats: dict, present: torch.Tensor) -> dict:
        """feats: {modality: (B, S, D_x)}; present: (B, S, K) bool, K in
        MODALITY_ORDER-filtered order. Returns {"unified": (B, S, dim),
        "uni": {modality: (B, S, dim)}} plus {"gate": (B, S, K, dim)} when
        K > 1. "uni" holds unmasked projections; callers apply their own validity mask."""
        proj = torch.stack([self.projectors[m](feats[m]) for m in self.modalities], dim=-2)  # (B, S, K, dim)
        uni = {m: proj[..., k, :] for k, m in enumerate(self.modalities)}
        present = present.unsqueeze(-1)
        proj = proj * present

        if self.K == 1:
            return {"unified": proj.squeeze(-2), "uni": uni}

        logits = self.gate(proj.flatten(-2)).view(proj.shape)  # (B, S, K, dim)
        w = torch.softmax(logits.masked_fill(~present, -1e4), dim=-2)  # over K, per feature
        fused = (w * proj).sum(dim=-2) * present.any(dim=-2)
        return {"unified": fused, "gate": w, "uni": uni}
