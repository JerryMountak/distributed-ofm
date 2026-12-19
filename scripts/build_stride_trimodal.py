"""Assemble the stride-specific trimodal cache from aligned source artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from distributed_ofm.data.trimodal_cache import (
    dataset_sha256, fault_onset_metadata, feature_spec, sha256_file,
)
from distributed_ofm.edge.data.extractors.stv import STV_STATS, densify_service_stats, service_vocab_from_stats
from distributed_ofm.edge.data.schemas import FaultEvent


def load_inputs(config):
    raw_path = Path(config["raw_output"])
    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    metric = torch.load(config["metric_output"], map_location="cpu", weights_only=False)
    observed = torch.load(config["observability_output"], map_location="cpu", weights_only=False)
    digest = sha256_file(raw_path)
    if metric["raw_sha256"] != digest or observed["raw_sha256"] != digest:
        raise ValueError("modality artifacts were not built from the same raw cache")
    if dataset_sha256(Path(config["dataset"])) != raw["dataset_sha256"]:
        raise ValueError("dataset differs from the raw cache")
    if raw["window_seconds"] != config["window_seconds"] or raw["stride_seconds"] != config["stride_seconds"]:
        raise ValueError("configured window parameters differ from raw cache")
    if (metric["model"] != config["metric_model"] or observed["log_model"] != config["log_model"]
            or observed["max_log_messages"] != config["max_log_messages"]):
        raise ValueError("configured encoders differ from modality artifacts")
    if (metric["metric"].shape[:2] != raw["x"].shape[:2]
            or observed["logs"].shape[:2] != raw["x"].shape[:2]):
        raise ValueError("modality rows do not match raw windows")
    if len(observed["trace_stats"]) != len(raw["x"]):
        raise ValueError("trace rows do not match raw windows")
    roots = raw["root_cause_service"]
    valid = roots >= 0
    if bool((roots[valid] >= raw["service_mask"].shape[1]).any()):
        raise ValueError("root-cause service is outside the service vocabulary")
    if bool((~raw["service_mask"][valid, roots[valid]]).any()):
        raise ValueError("root-cause service is inactive")
    return raw, metric, observed


def onset_metadata(raw):
    samples = [
        SimpleNamespace(faults=[
            FaultEvent(event["id"], event["service"], event["type"], event["start"], event["end"])
            for event in events
        ])
        for events in raw["injections"]
    ]
    windows = [
        (int(episode), float(bounds[0]), float(bounds[1]))
        for episode, bounds in zip(raw["sample_idx"], raw["window_bounds"], strict=True)
    ]
    return fault_onset_metadata(samples, windows)


def make_payload(config, raw, metric, observed):
    train = set(raw["split_episodes"]["train"])
    stats = observed["trace_stats"]
    vocab = service_vocab_from_stats(
        (stats[row] for row, episode in enumerate(raw["sample_idx"]) if int(episode) in train),
        max_keys=config["max_trace_keys"],
    )
    trace = densify_service_stats(stats, vocab, len(vocab), raw["service_vocab"], stats=STV_STATS)
    modalities = {"metric": metric["metric"], "log": observed["logs"], "trace": trace}
    if any(not bool(torch.isfinite(value).all()) for value in modalities.values()):
        raise ValueError("modality features contain nonfinite values")
    ticks, timestamps, before, flags = onset_metadata(raw)
    payload = {
        key: raw[key] for key in ("anomaly_type", "root_cause_service", "service_mask",
                                  "sample_idx", "window_bounds", "episode_names", "service_vocab",
                                  "fault_types", "split_episodes", "injections")
    }
    payload.update({
        "format_version": 1, "cache_name": "eadro_trimodal_seed42", "split_seed": 42,
        "embeddings": torch.cat(list(modalities.values()), dim=-1).unsqueeze(-2),
        "input_dims": {key: value.shape[-1] for key, value in modalities.items()},
        "fault_onset_tick": ticks, "fault_onset_timestamp": timestamps,
        "fault_onset_before_first_tick": before, "fault_onset_flag": flags,
        "trace_vocab": vocab, "trace_unknown_index": len(vocab),
        "trace_stats": STV_STATS, "sparse_trace_stats": stats,
        "max_trace_keys": config["max_trace_keys"], "max_log_messages": config["max_log_messages"],
        "log_encoder": observed["log_model"],
    })
    return payload


def attach_manifest(config, raw, metric, observed, payload):
    paths = [Path(config[key]).resolve() for key in (
        "raw_output", "metric_output", "observability_output", "split_checkpoint"
    )]
    paths.extend(sorted(Path(config["dataset"]).resolve().glob("*/data/*.fault-*.json")))
    hashes = {str(path): sha256_file(path) for path in paths}
    checkpoint = str(Path(config["split_checkpoint"]).resolve())
    split = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if split["seed"] != 42 or split["split_episodes"] != raw["split_episodes"]:
        raise ValueError("split checkpoint differs from raw cache")
    payload["source_cache_paths_and_sha256"] = hashes
    payload["manifest"] = {
        "checkpoint_path": checkpoint, "checkpoint_sha256": hashes[checkpoint],
        "dataset_path": str(Path(config["dataset"]).resolve()), "dataset_sha256": raw["dataset_sha256"],
        "window_size_seconds": raw["window_seconds"], "window_stride_seconds": raw["stride_seconds"],
        "feature_spec": feature_spec(payload),
        "fault_onset_source": "EADRO fault manifests; first overlapping metric window",
        "metric_model": metric["model"], "metric_model_sha256": metric["model_sha256"],
        "log_model_sha256": observed["log_model_sha256"],
    }


def build(config):
    output = Path(config["trimodal_output"])
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite {output} or {temporary}")
    raw, metric, observed = load_inputs(config)
    payload = make_payload(config, raw, metric, observed)
    attach_manifest(config, raw, metric, observed, payload)
    torch.save(payload, temporary)
    temporary.replace(output)
    print(f"saved {output}: {len(raw['x'])} windows", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    build(json.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
