from __future__ import annotations

from collections.abc import Mapping

import torch

from distributed_ofm.cloud.heads.unified_head import MultiTaskLoss


def weighted_prefix_multitask_loss(
    outputs: Mapping[int, Mapping[str, torch.Tensor]],
    anomaly_type: torch.Tensor,
    root_cause_service: torch.Tensor,
    prefix_weights: Mapping[int, float],
    *,
    class_weight: torch.Tensor | None = None,
    normal_idx: int = 0,
    lambda_cls: float = 1.0,
    lambda_rca: float = 1.0,
    lambda_det: float = 0.3,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Return weighted unified-head losses for every configured prefix."""
    dims = sorted(prefix_weights)
    if set(outputs) != set(dims):
        raise ValueError(f"expected outputs for prefixes {tuple(dims)}, got {tuple(outputs)}")

    criterion = MultiTaskLoss(
        lambda_cls=lambda_cls,
        lambda_rca=lambda_rca,
        lambda_det=lambda_det,
        normal_idx=normal_idx,
        class_weight=class_weight,
    )
    per_prefix = {
        dim: criterion(outputs[dim], anomaly_type, root_cause_service)[0]
        for dim in dims
    }
    total = torch.stack([prefix_weights[dim] * per_prefix[dim] for dim in dims]).sum()
    return total, per_prefix
