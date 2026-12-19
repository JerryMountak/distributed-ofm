"""Model and prefix helpers for trimodal per-service features."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from distributed_ofm.cloud.fusion.merging.per_service_gated import PerServiceGatedFusion
from distributed_ofm.cloud.heads.unified_head import UnifiedTaskHead
from distributed_ofm.edge.projection.nested_projector import NestedProjector
from distributed_ofm.edge.quantization.fake_quant import (
    FakeQuantize,
    FakeQuantChannel,
    quantization_spec_for_forward,
)
from distributed_ofm.edge.quantization.spec import QuantSpec
from distributed_ofm.training.losses import weighted_prefix_multitask_loss

FULL_DIM = 256
MODALITIES = ("metric", "log", "trace")


def truncated_prefix_weights(prefix_dims: Sequence[int], truncated_weight: float) -> dict[int, float]:
    """Weight ``truncated_weight`` on every prefix shorter than full width, 1.0 on full."""
    full = max(prefix_dims)
    return {dim: (truncated_weight if dim < full else 1.0) for dim in prefix_dims}


def truncate_and_pad(z: torch.Tensor, k: int) -> torch.Tensor:
    """Zero dimensions [k:] while preserving every leading axis, including S."""
    if not torch.is_tensor(z) or z.ndim == 0:
        raise ValueError("z must be a tensor with at least one dimension")
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("k must be an integer")
    if not 1 <= k <= z.shape[-1]:
        raise ValueError(f"k must be between 1 and D={z.shape[-1]}, got {k}")

    padded = z.clone()
    padded[..., k:] = 0
    if not torch.equal(padded[..., :k], z[..., :k]):
        raise AssertionError("truncate_and_pad changed values inside the retained prefix")
    if bool(torch.count_nonzero(padded[..., k:])):
        raise AssertionError("truncate_and_pad left nonzero values outside the retained prefix")
    return padded


class TrimodalPrefixModel(nn.Module):
    """Trainable fusion/projector/head over frozen cached modality embeddings."""

    def __init__(
        self,
        input_dims: dict[str, int],
        n_classes: int,
        prefix_dims: tuple[int, ...],
        *,
        normal_idx: int,
        dropout: float,
        truncated_prefix_weight: float,
        lambda_cls: float,
        lambda_rca: float,
        lambda_det: float,
        quantization_aware: bool = False,
        quantization_bits: int | None = None,
    ):
        super().__init__()
        self.input_dims = dict(input_dims)
        if tuple(self.input_dims) != MODALITIES:
            raise ValueError(
                f"input_dims must be ordered as {MODALITIES}, got {tuple(self.input_dims)}"
            )
        if any(dim <= 0 for dim in self.input_dims.values()):
            raise ValueError(f"modality input widths must be positive, got {self.input_dims}")
        self.n_classes = n_classes
        self.normal_idx = normal_idx
        self.prefix_dims = tuple(sorted(set(prefix_dims)))
        self.d_out = FULL_DIM
        if not self.prefix_dims or self.prefix_dims[-1] != self.d_out:
            raise ValueError(
                f"prefix_dims must include the full projector width {self.d_out}"
            )
        self.prefix_weights = truncated_prefix_weights(
            self.prefix_dims, truncated_prefix_weight
        )
        self.lambda_cls = lambda_cls
        self.lambda_rca = lambda_rca
        self.lambda_det = lambda_det
        self.quantization_aware = quantization_aware
        self.quantization_bits = quantization_bits
        self.fake_quantize = FakeQuantize()
        if quantization_bits is not None:
            QuantSpec(quantization_bits)
        self.fusion = PerServiceGatedFusion(
            dims=self.input_dims,
            dim=self.d_out,
            active_modalities=MODALITIES,
            dropout=dropout,
        )
        self.projector = NestedProjector(self.d_out, self.d_out)
        self.task_head = UnifiedTaskHead(
            dim=self.d_out,
            n_classes=n_classes,
            normal_idx=normal_idx,
            dropout=dropout,
        )

    def _project_modalities(
        self, x: torch.Tensor, service_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[-2] != 1:
            raise ValueError(
                "packed trimodal input must have shape (B,S,1,D_metric+D_log+D_trace), "
                f"got {tuple(x.shape)}"
            )
        if service_mask.shape != x.shape[:2]:
            raise ValueError(
                f"service_mask must have shape {tuple(x.shape[:2])}, got {tuple(service_mask.shape)}"
            )

        packed = x.squeeze(-2)
        expected_width = sum(self.input_dims.values())
        if packed.shape[-1] != expected_width:
            raise ValueError(
                f"packed input width must be {expected_width}, got {packed.shape[-1]}"
            )
        features: dict[str, torch.Tensor] = {}
        start = 0
        for modality, width in self.input_dims.items():
            features[modality] = packed[..., start : start + width]
            start += width

        aligned = torch.stack(
            [self.fusion.projectors[name](features[name]) for name in MODALITIES],
            dim=-2,
        )
        projected = self.projector(aligned)
        active = service_mask.bool()
        present = torch.stack(
            (
                active,
                features["log"].abs().sum(dim=-1) > 0,
                features["trace"].abs().sum(dim=-1) > 0,
            ),
            dim=-1,
        ) & active.unsqueeze(-1)
        return projected, present

    def _fuse(
        self,
        projected: torch.Tensor,
        present: torch.Tensor,
        prefix_dim: int | None,
        spec: QuantSpec | None = None,
        channel: FakeQuantChannel | None = None,
    ) -> torch.Tensor:
        dim = projected.shape[-1] if prefix_dim is None else prefix_dim
        if spec is None:
            embeddings = (
                projected if prefix_dim is None else truncate_and_pad(projected, prefix_dim)
            )
        else:
            prefix = projected[..., :dim]
            prefix = (
                channel.transmit(prefix, spec, item_mask=present)
                if channel is not None
                else self.fake_quantize(prefix, spec)
            )
            embeddings = torch.cat(
                (prefix, torch.zeros_like(projected[..., dim:])), dim=-1
            )

        present_expanded = present.unsqueeze(-1)
        embeddings = embeddings * present_expanded
        logits = self.fusion.gate(embeddings.flatten(-2)).view_as(embeddings)
        weights = torch.softmax(logits.masked_fill(~present_expanded, -1e4), dim=-2)
        fused = (weights * embeddings).sum(dim=-2)
        return fused * present.any(dim=-1, keepdim=True)

    def forward(
        self,
        x: torch.Tensor,
        service_mask: torch.Tensor | None = None,
        *,
        channel: FakeQuantChannel | None = None,
    ) -> dict[int, dict[str, torch.Tensor]]:
        if service_mask is None:
            service_mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        projected, present = self._project_modalities(x, service_mask)
        spec = quantization_spec_for_forward(
            training=self.training,
            quantization_aware=self.quantization_aware,
            quantization_bits=self.quantization_bits,
        )
        return {
            prefix_dim: self.task_head(
                self._fuse(
                    projected,
                    present,
                    prefix_dim,
                    spec=spec,
                    channel=channel,
                ).unsqueeze(-2),
                service_mask=service_mask,
            )
            for prefix_dim in self.prefix_dims
        }

    def loss(
        self,
        outputs: dict[int, dict[str, torch.Tensor]],
        anomaly_type: torch.Tensor,
        root_cause_service: torch.Tensor,
        class_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        return weighted_prefix_multitask_loss(
            outputs,
            anomaly_type,
            root_cause_service,
            self.prefix_weights,
            class_weight=class_weight,
            normal_idx=self.normal_idx,
            lambda_cls=self.lambda_cls,
            lambda_rca=self.lambda_rca,
            lambda_det=self.lambda_det,
        )
