"""Rebuild aligned raw metric windows and their source-injection labels."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from distributed_ofm.edge.data.schemas import FaultEvent, MetricSeries


def metric_arrays(
    metrics: list[MetricSeries], services: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return one aligned 1 Hz array in the canonical service/metric order."""
    names = sorted({metric.name for metric in metrics})
    if len(names) != 7:
        raise ValueError(f"expected seven metric names, got {names}")
    grouped = defaultdict(dict)
    for metric in metrics:
        service = metric.metadata["service"]
        if service not in services or metric.name in grouped[service]:
            raise ValueError(f"unknown or duplicate metric: {service}/{metric.name}")
        grouped[service][metric.name] = metric
    if not grouped:
        raise ValueError("episode has no metric streams")
    reference = np.asarray([ts for ts, _ in metrics[0].points], dtype=np.float64)
    if len(reference) < 2 or not np.all(np.diff(reference) == 1):
        raise ValueError("metric timestamps must be a nonempty 1 Hz sequence")
    values = np.zeros((len(services), len(names), len(reference)), dtype=np.float32)
    for service, streams in grouped.items():
        if set(streams) != set(names):
            raise ValueError(f"incomplete metrics for {service}")
        for index, name in enumerate(names):
            points = streams[name].points
            timestamps = np.asarray([ts for ts, _ in points], dtype=np.float64)
            channel = np.asarray([value for _, value in points], dtype=np.float32)
            if not np.array_equal(reference, timestamps) or not np.isfinite(channel).all():
                raise ValueError(f"unaligned or nonfinite metrics for {service}/{name}")
            values[services[service], index] = channel
    return reference, values


def make_windows(
    timestamps: np.ndarray, values: np.ndarray, size: int, stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the existing per-window z-score to aligned metric points."""
    if size < 2 or stride <= 0 or len(timestamps) <= size:
        raise ValueError("invalid metric window size, stride, or episode length")
    offsets = np.arange(0, len(timestamps) - size, stride)
    output = np.empty((len(offsets), *values.shape[:2], size), dtype=np.float32)
    for row, offset in enumerate(offsets):
        window = values[:, :, offset : offset + size]
        mean = window.mean(axis=-1, keepdims=True)
        std = window.std(axis=-1, keepdims=True)
        output[row] = (window - mean) / (std + 1e-6)
    starts = timestamps[offsets]
    bounds = torch.from_numpy(np.stack((starts, starts + size), axis=1))
    return torch.from_numpy(output), bounds


def detector_windows(timestamps, values, bounds):
    """Keep the original metric scale for the separately trained detector."""
    starts = bounds[:, 0].numpy()
    offsets = np.searchsorted(timestamps, starts)
    if np.any(offsets >= len(timestamps)) or not np.array_equal(timestamps[offsets], starts):
        raise ValueError("detector window starts do not match metric timestamps")
    sizes = bounds[:, 1].numpy() - starts
    if len(sizes) == 0 or np.any(sizes != sizes[0]) or sizes[0] != int(sizes[0]):
        raise ValueError("detector windows require a fixed integral duration")
    size = int(sizes[0])
    if size < 2 or np.any(offsets + size > len(timestamps)):
        raise ValueError("detector window extends beyond the metric stream")
    return torch.from_numpy(np.stack([values[:, :, offset:offset + size] for offset in offsets]))


def label_windows(
    bounds: torch.Tensor,
    faults: list[FaultEvent],
    services: dict[str, int],
    fault_types: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.zeros(len(bounds), dtype=torch.long)
    roots = torch.full((len(bounds),), -1, dtype=torch.long)
    for row, (start, end) in enumerate(bounds.tolist()):
        for fault in sorted(faults, key=lambda event: event.start_ts):
            if start < fault.end_ts and end > fault.start_ts:
                kind = "network" if fault.fault_type in {"network_delay", "network_loss"} else fault.fault_type
                if kind not in fault_types:
                    raise ValueError(f"unknown fault type: {kind}")
                labels[row] = fault_types.index(kind)
                roots[row] = services.get(fault.service, -1)
                break
    return labels, roots
