"""EADRO raw-metric episodes, fault typing and scope labels for the edge detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from distributed_ofm.data.eadro import LABEL_CACHE, PROJECT_ROOT
from distributed_ofm.data.trimodal_cache import DEFAULT_TRIMODAL_CACHE, load_trimodal_cache
from distributed_ofm.edge.data.loaders.eadro import EADROLoader
from distributed_ofm.edge.data.schemas import FaultEvent, MetricSeries

WINDOW_SIZE = 60
NORMAL_GUARD_S = 300  # "clean" normal windows start at least this far from any fault window
AMBIGUOUS_GUARD_S = 60  # service windows this close to an out-of-scope fault are not trained/scored


@dataclass
class EpisodeWindows:
    episode_id: int
    name: str
    starts: np.ndarray
    ends: np.ndarray
    windows: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    active_faults: np.ndarray
    faults: list[FaultEvent]


def ticks(episode, seconds: float) -> int:
    """A duration in the episode's window strides (ticks), at least 1."""
    stride = float(episode.starts[1] - episode.starts[0]) if len(episode.starts) > 1 else float(WINDOW_SIZE)
    return max(1, round(seconds / stride))


def build_windows(cache_path: Path | None = None, stride_s: int = 60) -> tuple[list[EpisodeWindows], dict[str, list[int]]]:
    """Build raw [N,T,M] windows in the order of a trimodal cache.

    Default: the canonical stride-60 cache. `cache_path` selects a stride-specific
    cache (e.g. the stride-15 one), whose windows have stride `stride_s`.
    """
    if cache_path is None:
        cache, _, _, _ = load_trimodal_cache(DEFAULT_TRIMODAL_CACHE, split_seed=42)
    else:
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    labels_cache = torch.load(LABEL_CACHE, map_location="cpu", weights_only=False)
    cached_x = labels_cache["x"]
    if not torch.is_tensor(cached_x) or cached_x.ndim != 4:
        raise ValueError("the canonical raw-window cache must contain x with shape [N,S,M,T]")
    if cached_x.shape[-1] != WINDOW_SIZE:
        raise ValueError(f"expected {WINDOW_SIZE} metric ticks per canonical window, got {cached_x.shape[-1]}")
    sample_idx = np.asarray(cache["sample_idx"], dtype=np.int64)
    if cache_path is None and not np.array_equal(sample_idx, labels_cache["sample_idx"].cpu().numpy()):
        raise ValueError("trimodal and raw metric caches disagree on canonical window order")

    samples = EADROLoader(str(PROJECT_ROOT / "data" / "datasets" / "eadro")).load(
        faults=True, load_logs=False, load_traces=False
    )
    episode_names = cache["episode_names"]
    if [sample.sample_id for sample in samples] != episode_names:
        raise ValueError("raw EADRO episode order differs from the seed-42 trimodal cache")

    service_metrics: dict[str, set[str]] = {}
    for sample in samples:
        for metric in sample.signals.get("metrics", []):
            service_metrics.setdefault(metric.metadata["service"], set()).add(metric.name)
    service_vocab = labels_cache["service_vocab"]
    if set(service_metrics) != set(service_vocab):
        raise ValueError("raw metric services do not match the canonical service vocabulary")
    metric_names = {service: sorted(names) for service, names in service_metrics.items()}
    if {len(names) for names in metric_names.values()} != {cached_x.shape[2]}:
        raise ValueError("per-service metric dimensions differ from the canonical raw-window cache")

    bounds = cache["window_bounds"].numpy()
    episodes: list[EpisodeWindows] = []
    rebuilt_fault_labels = np.zeros(len(sample_idx), dtype=bool)
    for episode_id, sample in enumerate(samples):
        rows = np.flatnonzero(sample_idx == episode_id)
        rows = rows[np.argsort(bounds[rows, 0])]
        starts, ends = bounds[rows, 0], bounds[rows, 1]
        if not len(rows):
            raise ValueError(f"episode {sample.sample_id!r} has no canonical metric windows")
        if not np.allclose(ends - starts, WINDOW_SIZE):
            raise ValueError(f"episode {sample.sample_id!r} has non-canonical window lengths")
        if len(starts) > 1 and not np.allclose(np.diff(starts), stride_s):
            raise ValueError(f"episode {sample.sample_id!r} has non-canonical window stride")

        grouped: dict[str, dict[str, MetricSeries]] = {}
        for metric in sample.signals.get("metrics", []):
            service = metric.metadata["service"]
            if metric.name in grouped.setdefault(service, {}):
                raise ValueError(f"duplicate metric {metric.name!r} for {service!r} in {sample.sample_id!r}")
            grouped[service][metric.name] = metric

        raw_metrics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for service, streams in grouped.items():
            names = metric_names[service]
            reference = np.asarray([ts for ts, _ in streams[names[0]].points], dtype=np.float64)
            columns = []
            for name in names:
                points = streams[name].points
                timestamps = np.asarray([ts for ts, _ in points], dtype=np.float64)
                values = np.asarray([value for _, value in points], dtype=np.float32)
                if not np.array_equal(timestamps, reference):
                    raise ValueError(f"unaligned raw metric timestamps for {service!r} in {sample.sample_id!r}")
                columns.append(values)
            raw_metrics[service] = (reference, np.column_stack(columns))

        injected_services: list[set[str]] = []
        active_faults: list[bool] = []
        for start, end in zip(starts, ends, strict=True):
            overlapping = [
                fault for fault in (sample.faults or []) if start < fault.end_ts and end > fault.start_ts
            ]
            services = {fault.service for fault in overlapping}
            active_faults.append(bool(services))
            injected_services.append(services)
            missing = services - grouped.keys()
            if missing:
                raise ValueError(f"fault service(s) lack metrics in {sample.sample_id}: {sorted(missing)}")

        per_service: dict[str, list[np.ndarray]] = {}
        per_service_labels: dict[str, np.ndarray] = {}
        for service, (timestamps, values) in raw_metrics.items():
            service_windows = []
            for start, end in zip(starts, ends, strict=True):
                left = np.searchsorted(timestamps, start, side="left")
                right = np.searchsorted(timestamps, end, side="left")
                matrix = values[left:right]
                if matrix.shape != (WINDOW_SIZE, len(metric_names[service])):
                    raise ValueError(
                        f"expected {WINDOW_SIZE} aligned metric points for {service}, got "
                        f"{matrix.shape} in episode {sample.sample_id!r}"
                    )
                if not np.isfinite(matrix).all():
                    raise ValueError(f"non-finite raw values for {service}, episode {sample.sample_id!r}")
                service_windows.append(matrix)
            per_service[service] = service_windows
            per_service_labels[service] = np.asarray(
                [int(service in injected) for injected in injected_services], dtype=np.int64
            )

        rebuilt_fault_labels[rows] = active_faults
        episodes.append(
            EpisodeWindows(
                episode_id=episode_id,
                name=sample.sample_id,
                starts=starts,
                ends=ends,
                windows={service: np.stack(items) for service, items in per_service.items()},
                labels=per_service_labels,
                active_faults=np.asarray(active_faults, dtype=bool),
                faults=list(sample.faults or []),
            )
        )

    canonical_fault_labels = cache["anomaly_type"].numpy() != 0
    if not np.array_equal(rebuilt_fault_labels, canonical_fault_labels):
        mismatches = int(np.count_nonzero(rebuilt_fault_labels != canonical_fault_labels))
        raise ValueError(f"fault-period labels do not align with the canonical cache ({mismatches} windows)")
    return episodes, cache["split_episodes"]


def fault_ticks(episode: EpisodeWindows, fault: FaultEvent) -> np.ndarray:
    return np.flatnonzero((episode.starts < fault.end_ts) & (episode.ends > fault.start_ts))


def clean_normal_mask(episode: EpisodeWindows) -> np.ndarray:
    """Fault-free ticks at least NORMAL_GUARD_S away from any fault window."""
    normal = ~episode.active_faults
    clean = normal.copy()
    faulty = np.flatnonzero(episode.active_faults)
    if len(faulty):
        for tick in np.flatnonzero(normal):
            clean[tick] = np.min(np.abs(faulty - tick)) >= ticks(episode, NORMAL_GUARD_S)
    return clean


def window_fault_types(episode: EpisodeWindows) -> dict[str, np.ndarray]:
    """Per service and window, the fault type with the largest overlap ('' if none)."""
    n = len(episode.starts)
    types = {s: np.full(n, "", dtype=object) for s in episode.windows}
    best = {s: np.zeros(n) for s in episode.windows}
    for fault in episode.faults:
        if fault.service not in types:
            continue
        overlap = np.clip(
            np.minimum(episode.ends, fault.end_ts) - np.maximum(episode.starts, fault.start_ts), 0, None
        )
        better = overlap > best[fault.service]
        types[fault.service][better] = fault.fault_type
        best[fault.service][better] = overlap[better]
    return types


@dataclass
class ScopedLabels:
    labels: dict[str, np.ndarray]  # 1 = in-scope fault window of that service
    keep: dict[str, np.ndarray]  # False = out-of-scope fault or ambiguous window (dropped)


def scoped_labels(episode: EpisodeWindows, in_scope: set[str]) -> ScopedLabels:
    """Per-service labels restricted to in-scope fault types.

    Windows whose dominant fault is out of scope, windows that overlap both an
    in-scope and an out-of-scope fault of the service, and windows within
    AMBIGUOUS_GUARD_S of an out-of-scope window are dropped, not labeled.
    """
    types = window_fault_types(episode)
    labels, keep = {}, {}
    for service, kinds in types.items():
        positive = np.asarray([k in in_scope for k in kinds])
        out = np.asarray([k != "" and k not in in_scope for k in kinds])
        for fault in episode.faults:
            if fault.service == service and fault.fault_type not in in_scope:
                out |= (episode.starts < fault.end_ts) & (episode.ends > fault.start_ts)
        near = np.zeros_like(out)
        for tick in np.flatnonzero(out & ~positive):
            guard = ticks(episode, AMBIGUOUS_GUARD_S)
            near[max(0, tick - guard) : tick + guard + 1] = True
        drop = (near & ~positive) | (positive & out)
        labels[service] = (positive & ~drop).astype(np.int64)
        keep[service] = ~drop
    return ScopedLabels(labels, keep)
