from __future__ import annotations

import argparse
import bisect
import hashlib
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from distributed_ofm.data.eadro import (
    FEATURE_CACHE,
    LABEL_CACHE,
    PROJECT_ROOT,
    load_experiment_data,
)
from distributed_ofm.edge.data.extractors.stv import (
    STV_STATS,
    densify_service_stats,
    service_vocab_from_stats,
    window_service_stats,
)
from distributed_ofm.edge.data.loaders.eadro import EADROLoader
from distributed_ofm.edge.data.schemas import LogStream
from distributed_ofm.edge.encoders.logs import SBERTLogEncoder
from distributed_ofm.edge.preprocessing.logs import BasicLogPreprocessor
from distributed_ofm.training.trimodal_prefix import MODALITIES

DEFAULT_SPLIT_CHECKPOINT = PROJECT_ROOT / "results" / "eadro" / "matryoshka" / "seed42.pt"
DEFAULT_LOG_CACHE = PROJECT_ROOT / "data" / "features" / "logs_eadro_per_service_aligned.pt"
DEFAULT_TRACE_CACHE = PROJECT_ROOT / "data" / "features" / "per_service_stats_eadro_path.pt"
DEFAULT_TRIMODAL_CACHE = PROJECT_ROOT / "data" / "features" / "eadro_trimodal_seed42_cache.pt"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "datasets" / "eadro"
WINDOW_SIZE = 60
WINDOW_STRIDE = 60


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_sha256(root: Path) -> str:
    """Hash the relative paths and contents of the raw fault dataset files."""
    paths = sorted(path for data in root.glob("*/data") for path in data.rglob("*")
                   if path.is_file() and path.name != ".DS_Store")
    if not paths:
        raise ValueError(f"raw EADRO dataset has no data files: {root}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def feature_spec(payload: dict) -> dict:
    return {
        "input_dims": payload["input_dims"],
        "log_encoder": payload["log_encoder"],
        "max_log_messages": payload["max_log_messages"],
        "max_trace_keys": payload["max_trace_keys"],
        "trace_stats": list(payload["trace_stats"]),
        "trace_vocab": payload["trace_vocab"],
    }


def _episode_split_from_checkpoint(
    checkpoint_path: Path,
    sample_idx: np.ndarray,
    split_seed: int,
) -> tuple[dict[str, list[int]], dict[str, np.ndarray]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"seed-{split_seed} split checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if int(checkpoint.get("seed", -1)) != split_seed:
        raise ValueError(f"split checkpoint seed {checkpoint.get('seed')} does not match requested seed {split_seed}")
    
    episodes = checkpoint.get("split_episodes")
    if not isinstance(episodes, dict) or set(episodes) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("split checkpoint must contain train, validation, and test episode lists")
    
    return load_episode_split_payload(episodes, sample_idx)


def load_episode_split_payload(
    episodes: dict | None,
    sample_idx: np.ndarray,
) -> tuple[dict[str, list[int]], dict[str, np.ndarray]]:
    if not isinstance(episodes, dict) or set(episodes) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("trimodal cache must contain train, validation, and test episode lists")
    
    split_episodes = {name: sorted(int(group) for group in episodes[name]) for name in episodes}
    split_sets = {name: set(groups) for name, groups in split_episodes.items()}
    partitions = (("train", "validation"), ("train", "test"), ("validation", "test"))
    if any(split_sets[left] & split_sets[right] for left, right in partitions):
        raise ValueError(f"episode split overlaps across partitions: {split_episodes}")
    
    cache_groups = {int(group) for group in np.unique(sample_idx)}
    if set.union(*split_sets.values()) != cache_groups:
        raise ValueError("trimodal cache split episodes do not cover the sample IDs")
    
    indices = {name: np.flatnonzero(np.isin(sample_idx, groups)) for name, groups in split_episodes.items()}
    if any(not len(part) for part in indices.values()):
        raise ValueError(f"trimodal cache split contains an empty partition: {split_episodes}")
    
    return split_episodes, indices


def _build_canonical_windows(
    samples: list,
    service_vocab: dict[str, int],
    fault_types: list[str],
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> tuple[list[tuple[int, float, float]], np.ndarray, np.ndarray]:
    windows: list[tuple[int, float, float]] = []
    labels: list[int] = []
    root_causes: list[int] = []
    fault_to_idx = {name: index for index, name in enumerate(fault_types)}

    for sample_idx, sample in enumerate(samples):
        metrics = sample.signals.get("metrics", [])
        if not metrics:
            continue
        
        all_ts = sorted({timestamp for metric in metrics for timestamp, _ in metric.points})
        if not all_ts:
            continue
        
        current = all_ts[0]
        while current + window_size <= all_ts[-1]:
            lo = bisect.bisect_left(all_ts, current)
            hi = bisect.bisect_left(all_ts, current + window_size)
            if lo < hi:
                anomaly_type, root_cause = 0, -1
                
                for fault in sample.faults or []:
                    if current < fault.end_ts and current + window_size > fault.start_ts:
                        fault_type = "network" if fault.fault_type in ("network_delay", "network_loss") else fault.fault_type
                        anomaly_type = fault_to_idx.get(fault_type, 0)
                        root_cause = service_vocab.get(fault.service, -1)
                        break
                
                windows.append((sample_idx, current, current + window_size))
                labels.append(anomaly_type)
                root_causes.append(root_cause)
            current += stride

    return (
        windows,
        np.asarray(labels, dtype=np.int64),
        np.asarray(root_causes, dtype=np.int64),
    )


def fault_onset_metadata(
    samples: list,
    windows: list[tuple[int, float, float]],
) -> tuple[list[int | None], list[float | None], list[bool], torch.Tensor]:
    windows_by_episode: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for row, (episode_id, start, end) in enumerate(windows):
        windows_by_episode[episode_id].append((row, start, end))

    onset_ticks: list[int | None] = [None] * len(samples)
    onset_timestamps: list[float | None] = [None] * len(samples)
    onset_before_first_tick = [False] * len(samples)
    onset_flags = torch.zeros(len(windows), dtype=torch.bool)

    for episode_id, sample in enumerate(samples):
        episode_windows = windows_by_episode.get(episode_id, [])
        if not episode_windows:
            continue
        faults = [
            fault
            for fault in (sample.faults or [])
            if fault.start_ts < episode_windows[-1][2]
            and fault.end_ts > episode_windows[0][1]
        ]
        if not faults:
            continue

        onset = min(faults, key=lambda fault: fault.start_ts)
        overlapping_tick = next(
            (
                tick
                for tick, (_, start, end) in enumerate(episode_windows)
                if start < onset.end_ts and end > onset.start_ts
            ),
            None,
        )
        if overlapping_tick is None:
            continue
        onset_ticks[episode_id] = overlapping_tick
        onset_timestamps[episode_id] = float(onset.start_ts)
        onset_before_first_tick[episode_id] = (
            onset.start_ts < episode_windows[0][1]
        )
        onset_flags[episode_windows[overlapping_tick][0]] = True

    return onset_ticks, onset_timestamps, onset_before_first_tick, onset_flags


def build_trimodal_cache(
    *,
    cache_path: Path = DEFAULT_TRIMODAL_CACHE,
    split_checkpoint: Path = DEFAULT_SPLIT_CHECKPOINT,
    feature_cache: Path = FEATURE_CACHE,
    label_cache: Path = LABEL_CACHE,
    log_cache: Path = DEFAULT_LOG_CACHE,
    trace_cache: Path = DEFAULT_TRACE_CACHE,
    split_seed: int = 42,
    max_trace_keys: int = 512,
    max_log_messages: int = 50,
    device: str = "cpu",
) -> dict:
    """Rebuild canonical log/trace features using the established cache recipe."""
    if split_seed != 42:
        raise ValueError("the trimodal cache is defined against the seed-42 episode split")
    if max_trace_keys <= 0 or max_log_messages <= 0:
        raise ValueError("max_trace_keys and max_log_messages must be positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {device!r}, but CUDA is unavailable")
    
    for path in (feature_cache, label_cache, log_cache, trace_cache, split_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"required cache/checkpoint not found: {path}")

    data = load_experiment_data(feature_cache, label_cache)
    labels = torch.load(label_cache, map_location="cpu", weights_only=False)
    legacy_logs = torch.load(log_cache, map_location="cpu", weights_only=False)
    legacy_trace = torch.load(trace_cache, map_location="cpu", weights_only=False)
    
    service_vocab = labels.get("service_vocab")
    if not isinstance(service_vocab, dict) or sorted(service_vocab.values()) != list(range(len(service_vocab))):
        raise ValueError("raw label cache must contain a contiguous canonical service_vocab")
    
    fault_types = labels.get("fault_types")
    if not isinstance(fault_types, list):
        raise TypeError("raw label cache must contain fault_types")

    samples = EADROLoader(str(DEFAULT_DATASET)).load(
        faults=True, load_logs=True, load_traces=True
    )
    windows, rebuilt_labels, rebuilt_rc = _build_canonical_windows(
        samples,
        service_vocab,
        fault_types,
    )
    
    sample_idx = np.asarray([window[0] for window in windows], dtype=np.int64)
    if not np.array_equal(sample_idx, labels["sample_idx"].cpu().numpy()):
        raise ValueError("raw EADRO window episode order does not match the canonical label cache")
    if not np.array_equal(rebuilt_labels, data["anomaly_type"].numpy()):
        raise ValueError("raw EADRO labels do not match the canonical label cache row by row")
    (
        fault_onset_ticks,
        fault_onset_timestamps,
        fault_onset_before_first_tick,
        fault_onset_flags,
    ) = fault_onset_metadata(samples, windows)
    
    root_cause_mismatches = int((rebuilt_rc != data["root_cause_service"].numpy()).sum())
    if root_cause_mismatches:
        warnings.warn(
            f"raw fault metadata yields different root-cause services for {root_cause_mismatches} "
            "windows; preserving the canonical cached root-cause labels",
            RuntimeWarning,
            stacklevel=2,
        )
    if data["features"].shape[:3] != labels["x"].shape[:3]:
        raise ValueError("metric feature cache and canonical raw windows disagree on (N,S,M)")
    
    if labels["x"].shape[1] != len(service_vocab):
        raise ValueError("raw windows and service vocabulary disagree on the service axis")
    
    raw_service_names = {
        metric.metadata.get("service", "unknown") for sample in samples for metric in sample.signals.get("metrics", [])
    }
    if raw_service_names != set(service_vocab):
        raise ValueError("raw metric service names do not match the canonical service vocabulary")

    split_episodes, split_indices = _episode_split_from_checkpoint(
        split_checkpoint,
        sample_idx,
        split_seed,
    )
    
    trace_source_stats = legacy_trace.get("stats")
    if not isinstance(trace_source_stats, list) or len(trace_source_stats) != len(windows):
        raise ValueError("legacy trace cache must contain one sparse stats record per canonical window")
    if dict(legacy_trace.get("service_to_idx", {})) != service_vocab:
        raise ValueError("legacy trace cache service order differs from the raw label cache")
    if not torch.is_tensor(legacy_logs.get("log_nodes")):
        raise ValueError("legacy log cache must contain log_nodes")
    if tuple(legacy_logs["log_nodes"].shape[:2]) != tuple(labels["x"].shape[:2]):
        raise ValueError("legacy log cache does not match canonical window/service dimensions")

    windows_by_episode: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for row, window in enumerate(windows):
        windows_by_episode[window[0]].append((row, window[1], window[2]))

    started = time.time()
    log_nodes = torch.zeros(
        len(windows),
        len(service_vocab),
        int(legacy_logs["log_nodes"].shape[-1]),
        dtype=torch.float32,
    )
    preprocessor = BasicLogPreprocessor()
    from huggingface_hub import snapshot_download

    local_model = snapshot_download(
        "sentence-transformers/all-MiniLM-L6-v2",
        local_files_only=True,
    )
    
    log_encoder = SBERTLogEncoder(model_name=local_model, device=device)
    for episode_idx, episode_windows in windows_by_episode.items():
        episode_logs = samples[episode_idx].signals.get("logs", {}) or {}
        for row, start, end in episode_windows:
            sliced = {
                service: LogStream(
                    entries=[entry for entry in stream.entries if entry[0] is not None and start <= entry[0] < end],
                    metadata=stream.metadata,
                )
                for service, stream in episode_logs.items()
                if service in service_vocab
            }
            texts = preprocessor.process_per_service(
                sliced,
                start,
                end,
                max_messages=max_log_messages,
            )
            text_rows = [
                (service_vocab[service], text)
                for service, text in (texts or {}).items()
                if service in service_vocab and text
            ]
            if text_rows:
                vectors = log_encoder.encode([text for _, text in text_rows]).float().cpu()
                for (service_idx, _), vector in zip(text_rows, vectors, strict=True):
                    log_nodes[row, service_idx] = vector
        if episode_idx % 3 == 0:
            print(
                f"  logs episode {episode_idx + 1}/{len(samples)} ({time.time() - started:.0f}s)",
                flush=True,
            )
    del log_encoder

    trace_stats: list[dict] = [{} for _ in windows]
    for episode_idx, episode_windows in windows_by_episode.items():
        cells = window_service_stats(
            samples[episode_idx].signals.get("traces", []),
            [(start, end) for _, start, end in episode_windows],
        )
        for (row, _, _), cell in zip(episode_windows, cells, strict=True):
            trace_stats[row] = cell

    if not torch.allclose(log_nodes, legacy_logs["log_nodes"].float(), atol=1e-4, rtol=1e-4):
        warnings.warn(
            "rebuilt log embeddings differ from the legacy log cache; the new cache will use rebuilt raw-data embeddings",
            RuntimeWarning,
            stacklevel=2,
        )
    legacy_base_stats = [{key: cell[:3] for key, cell in row.items()} for row in trace_source_stats]
    rebuilt_base_stats = [{key: cell[:3] for key, cell in row.items()} for row in trace_stats]
    if rebuilt_base_stats != legacy_base_stats:
        warnings.warn(
            "rebuilt base STV cells differ from the legacy cache; the new cache will use rebuilt raw-data stats",
            RuntimeWarning,
            stacklevel=2,
        )

    train_idx = split_indices["train"]
    trace_vocab = service_vocab_from_stats(
        (trace_stats[int(index)] for index in train_idx),
        max_keys=max_trace_keys,
    )
    trace_nodes = densify_service_stats(
        trace_stats,
        trace_vocab,
        len(trace_vocab),
        service_vocab,
        stats=STV_STATS,
    )
    modalities = {
        "metric": data["features"].mean(dim=2).float(),
        "log": log_nodes,
        "trace": trace_nodes,
    }
    if any(not bool(torch.isfinite(features).all()) for features in modalities.values()):
        raise ValueError("rebuilt modality features contain non-finite values")
    
    service_mask = data["service_mask"]
    if bool(torch.count_nonzero(log_nodes[~service_mask])):
        raise ValueError("rebuilt log cache contains values for inactive services")

    embeddings = torch.cat([modalities[name] for name in MODALITIES], dim=-1).unsqueeze(-2)
    bounds = torch.tensor([(start, end) for _, start, end in windows], dtype=torch.float64)
    fault_manifest_paths = sorted(
        DEFAULT_DATASET.glob(
            "*/data/*.fault-*.json"
        )
    )
    source_paths = (
        feature_cache,
        label_cache,
        log_cache,
        trace_cache,
        split_checkpoint,
        *fault_manifest_paths,
    )
    cache_hashes = {str(path.resolve()): sha256_file(path.resolve()) for path in source_paths}
    payload = {
        "format_version": 1,
        "cache_name": "eadro_trimodal_seed42",
        "embeddings": embeddings,
        "input_dims": {name: int(modalities[name].shape[-1]) for name in MODALITIES},
        "anomaly_type": data["anomaly_type"],
        "root_cause_service": data["root_cause_service"],
        "service_mask": service_mask,
        "sample_idx": torch.from_numpy(sample_idx),
        "window_bounds": bounds,
        "episode_names": [sample.sample_id for sample in samples],
        "fault_onset_tick": fault_onset_ticks,
        "fault_onset_timestamp": fault_onset_timestamps,
        "fault_onset_before_first_tick": fault_onset_before_first_tick,
        "fault_onset_flag": fault_onset_flags,
        "service_vocab": service_vocab,
        "fault_types": fault_types,
        "root_cause_label_mismatches_vs_raw_faults": root_cause_mismatches,
        "trace_vocab": trace_vocab,
        "trace_unknown_index": len(trace_vocab),
        "split_seed": split_seed,
        "split_episodes": split_episodes,
        "max_trace_keys": max_trace_keys,
        "max_log_messages": max_log_messages,
        "log_encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "trace_stats": STV_STATS,
        "source_cache_paths_and_sha256": cache_hashes,
    }
    payload["manifest"] = {
        "checkpoint_path": str(split_checkpoint.resolve()),
        "checkpoint_sha256": cache_hashes[str(split_checkpoint.resolve())],
        "dataset_path": str(DEFAULT_DATASET.resolve()),
        "dataset_sha256": dataset_sha256(DEFAULT_DATASET),
        "window_size_seconds": WINDOW_SIZE,
        "window_stride_seconds": WINDOW_STRIDE,
        "feature_spec": feature_spec(payload),
        "fault_onset_source": (
            "EADRO *.fault-*.json faults[].start/duration parsed as Unix seconds; "
            "onset tick is the first metric window overlapping the earliest fault "
            "interval in each episode, with no additional timezone conversion"
        ),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(cache_path)
    return payload


def load_trimodal_cache(
    cache_path: Path = DEFAULT_TRIMODAL_CACHE,
    split_seed: int = 42,
) -> tuple[dict, dict[str, int], dict[str, int], dict[str, str]]:
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"trimodal cache not found: {cache_path}; build it with `python -m distributed_ofm.data.trimodal_cache`"
        )
    
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or payload.get("cache_name") != "eadro_trimodal_seed42":
        raise ValueError(f"unsupported trimodal cache format in {cache_path}")
    if payload.get("split_seed") != split_seed:
        raise ValueError(f"trimodal cache split seed {payload.get('split_seed')} != requested seed {split_seed}")
    
    embeddings = payload.get("embeddings")
    if not torch.is_tensor(embeddings) or embeddings.ndim != 4 or embeddings.shape[-2] != 1:
        raise ValueError("trimodal cache embeddings must have shape (N,S,1,D_total)")
    
    sample_idx = payload.get("sample_idx")
    labels = payload.get("anomaly_type")
    root_causes = payload.get("root_cause_service")
    service_mask = payload.get("service_mask")
    if not all(torch.is_tensor(value) for value in (sample_idx, labels, root_causes, service_mask)):
        raise ValueError("trimodal cache is missing sample IDs, labels, or service mask")
    if sample_idx.shape != labels.shape or labels.shape != root_causes.shape or service_mask.shape != embeddings.shape[:2]:
        raise ValueError("trimodal cache row counts or service dimensions are inconsistent")
    if sample_idx.numel() == 0:
        raise ValueError("trimodal cache cannot be empty")
    
    input_dims = payload.get("input_dims")
    if (
        not isinstance(input_dims, dict)
        or tuple(input_dims) != MODALITIES
        or sum(input_dims.values()) != embeddings.shape[-1]
    ):
        raise ValueError("trimodal cache modality dimensions do not match its packed embeddings")
    
    split_episodes, _ = load_episode_split_from_payload(payload, sample_idx.numpy(), split_seed)
    cache_hashes = payload.get("source_cache_paths_and_sha256")
    if not isinstance(cache_hashes, dict):
        raise TypeError("trimodal cache is missing source-cache hashes")
    for source_path, expected_hash in cache_hashes.items():
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"trimodal cache source is missing: {path}")
        if sha256_file(path) != expected_hash:
            raise ValueError(f"trimodal cache source has changed since cache creation: {path}")
    for key in (
        "episode_names",
        "window_bounds",
        "service_vocab",
        "fault_types",
        "trace_vocab",
    ):
        if key not in payload:
            raise ValueError(f"trimodal cache is missing {key}")
    if len(payload["episode_names"]) <= int(sample_idx.max()):
        raise ValueError("trimodal cache episode_names do not cover sample_idx")
    if payload["window_bounds"].shape != (len(sample_idx), 2):
        raise ValueError("trimodal cache window_bounds must have shape (N, 2)")
    fault_onset_ticks = payload.get("fault_onset_tick")
    if (
        not isinstance(fault_onset_ticks, list)
        or len(fault_onset_ticks) != len(payload["episode_names"])
    ):
        raise ValueError(
            "trimodal cache fault_onset_tick must have one entry per episode"
        )
    fault_onset_timestamps = payload.get("fault_onset_timestamp")
    if (
        not isinstance(fault_onset_timestamps, list)
        or len(fault_onset_timestamps) != len(payload["episode_names"])
    ):
        raise ValueError(
            "trimodal cache fault_onset_timestamp must have one entry per episode"
        )
    fault_onset_before_first_tick = payload.get(
        "fault_onset_before_first_tick"
    )
    if (
        not isinstance(fault_onset_before_first_tick, list)
        or len(fault_onset_before_first_tick) != len(payload["episode_names"])
    ):
        raise ValueError(
            "trimodal cache fault_onset_before_first_tick must have one entry per episode"
        )
    fault_onset_flags = payload.get("fault_onset_flag")
    if (
        not torch.is_tensor(fault_onset_flags)
        or fault_onset_flags.shape != sample_idx.shape
        or fault_onset_flags.dtype != torch.bool
    ):
        raise ValueError("trimodal cache fault_onset_flag must have shape (N,)")
    manifest = payload.get("manifest")
    if not isinstance(manifest, dict):
        raise TypeError("trimodal cache manifest must be a mapping")
    if not isinstance(manifest.get("fault_onset_source"), str) or not manifest["fault_onset_source"]:
        raise ValueError("trimodal cache manifest is missing fault onset source")
    checkpoint_path = manifest.get("checkpoint_path")
    if not isinstance(checkpoint_path, str) or manifest.get("checkpoint_sha256") != cache_hashes.get(checkpoint_path) or checkpoint_path not in cache_hashes:
        raise ValueError("trimodal cache manifest checkpoint hash does not match sources")
    dataset_path = manifest.get("dataset_path")
    if not isinstance(dataset_path, str) or dataset_sha256(Path(dataset_path)) != manifest.get("dataset_sha256"):
        raise ValueError("trimodal cache dataset hash does not match manifest")
    window_size = manifest.get("window_size_seconds")
    window_stride = manifest.get("window_stride_seconds")
    if (isinstance(window_size, bool) or not isinstance(window_size, int) or window_size != WINDOW_SIZE
            or isinstance(window_stride, bool) or not isinstance(window_stride, int) or window_stride <= 0):
        raise ValueError("trimodal cache manifest has invalid window parameters")
    try:
        actual_spec = feature_spec(payload)
    except KeyError as exc:
        raise ValueError(f"trimodal cache is missing feature specification field: {exc}") from exc
    if manifest.get("feature_spec") != actual_spec:
        raise ValueError("trimodal cache feature specification does not match manifest")
    bounds = payload["window_bounds"]
    if not torch.all(bounds[:, 1] - bounds[:, 0] == window_size):
        raise ValueError("trimodal cache window sizes do not match manifest")
    for episode_id in range(len(payload["episode_names"])):
        rows = torch.nonzero(sample_idx == episode_id, as_tuple=True)[0]
        episode_bounds = bounds[rows]
        if len(rows) > 1:
            steps = episode_bounds[1:, 0] - episode_bounds[:-1, 0]
            if bool(((steps <= 0) | (steps.remainder(window_stride) != 0)).any()):
                raise ValueError(f"trimodal cache episode {episode_id} has invalid window stride")
        tick = fault_onset_ticks[episode_id]
        timestamp = fault_onset_timestamps[episode_id]
        before = fault_onset_before_first_tick[episode_id]
        if not isinstance(before, bool):
            raise ValueError(f"trimodal cache episode {episode_id} has invalid onset censoring")
        expected_flags = torch.zeros(len(rows), dtype=torch.bool)
        if tick is None:
            if timestamp is not None or before:
                raise ValueError(f"trimodal cache episode {episode_id} has inconsistent onset metadata")
        else:
            if isinstance(tick, bool) or not isinstance(tick, int) or not 0 <= tick < len(rows):
                raise ValueError(f"trimodal cache episode {episode_id} has invalid onset tick")
            if not isinstance(timestamp, (int, float)) or not np.isfinite(timestamp):
                raise ValueError(f"trimodal cache episode {episode_id} has invalid onset timestamp")
            if timestamp >= float(episode_bounds[tick, 1]) or (tick > 0 and timestamp < float(episode_bounds[tick - 1, 1])):
                raise ValueError(f"trimodal cache episode {episode_id} onset does not match windows")
            if before != (timestamp < float(episode_bounds[0, 0])):
                raise ValueError(f"trimodal cache episode {episode_id} has inconsistent onset censoring")
            expected_flags[tick] = True
        if not torch.equal(fault_onset_flags[rows], expected_flags):
            raise ValueError(f"trimodal cache episode {episode_id} has inconsistent onset flags")

    return (
        {
            "embeddings": embeddings.float(),
            "anomaly_type": labels.long(),
            "root_cause_service": root_causes.long(),
            "service_mask": service_mask.bool(),
            "sample_idx": sample_idx.cpu().numpy(),
            "service_vocab": payload["service_vocab"],
            "fault_types": payload["fault_types"],
            "split_episodes": split_episodes,
            "episode_names": payload["episode_names"],
            "window_bounds": payload["window_bounds"],
            **{key: payload[key] for key in ("injections", "sparse_trace_stats") if key in payload},
            "fault_onset_tick": fault_onset_ticks,
            "fault_onset_timestamp": fault_onset_timestamps,
            "fault_onset_before_first_tick": fault_onset_before_first_tick,
            "fault_onset_flag": (
                fault_onset_flags.bool() if fault_onset_flags is not None else None
            ),
            "manifest": manifest,
            "trace_stat_names": payload.get("trace_stats"),
            "max_trace_keys": int(payload.get("max_trace_keys", 512)),
        },
        {name: int(width) for name, width in input_dims.items()},
        {str(key): int(index) for key, index in payload["trace_vocab"].items()},
        cache_hashes,
    )


def load_episode_split_from_payload(
    payload: dict,
    sample_idx: np.ndarray,
    split_seed: int,
) -> tuple[dict[str, list[int]], dict[str, np.ndarray]]:
    if payload.get("split_seed") != split_seed:
        raise ValueError(f"cache split seed {payload.get('split_seed')} does not match {split_seed}")
    
    return load_episode_split_payload(payload.get("split_episodes"), sample_idx)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the canonical EADRO trimodal feature cache.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_TRIMODAL_CACHE)
    parser.add_argument("--split-checkpoint", type=Path, default=DEFAULT_SPLIT_CHECKPOINT)
    parser.add_argument("--feature-cache", type=Path, default=FEATURE_CACHE)
    parser.add_argument("--label-cache", type=Path, default=LABEL_CACHE)
    parser.add_argument("--log-cache", type=Path, default=DEFAULT_LOG_CACHE)
    parser.add_argument("--trace-cache", type=Path, default=DEFAULT_TRACE_CACHE)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--max-trace-keys", type=int, default=512)
    parser.add_argument("--max-log-messages", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    build_trimodal_cache(
        cache_path=args.cache,
        split_checkpoint=args.split_checkpoint,
        feature_cache=args.feature_cache,
        label_cache=args.label_cache,
        log_cache=args.log_cache,
        trace_cache=args.trace_cache,
        split_seed=args.split_seed,
        max_trace_keys=args.max_trace_keys,
        max_log_messages=args.max_log_messages,
        device=args.device,
    )


if __name__ == "__main__":
    main()
