"""Rebuild log embeddings and sparse trace statistics for aligned windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from distributed_ofm.data.observability_windows import episode_observability
from distributed_ofm.data.trimodal_cache import sha256_file
from distributed_ofm.edge.data.extractors.stv import STV_STATS, densify_service_stats
from distributed_ofm.edge.data.loaders.eadro import EADROLoader
from distributed_ofm.edge.encoders.logs import SBERTLogEncoder


def validate_episode(raw, reference, episode, logs, stats):
    rows = torch.nonzero(raw["sample_idx"] == episode, as_tuple=True)[0]
    old_rows = torch.nonzero(reference["sample_idx"] == episode, as_tuple=True)[0]
    bounds = raw["window_bounds"][rows]
    old_bounds = reference["window_bounds"][old_rows]
    positions = torch.searchsorted(bounds[:, 0].contiguous(), old_bounds[:, 0].contiguous())
    if bool((positions >= len(bounds)).any()) or not torch.equal(bounds[positions], old_bounds):
        raise ValueError(f"reference observability windows differ for episode {episode}")
    metric_width = reference["input_dims"]["metric"]
    log_width = reference["input_dims"]["log"]
    old = reference["embeddings"][old_rows, :, 0]
    if not torch.allclose(logs[positions], old[:, :, metric_width:metric_width + log_width], atol=1e-4, rtol=1e-4):
        raise ValueError(f"log embeddings differ from reference for episode {episode}")
    vocab = reference["trace_vocab"]
    trace = densify_service_stats(
        [stats[int(index)] for index in positions], vocab, len(vocab),
        reference["service_vocab"], stats=STV_STATS,
    )
    if not torch.allclose(trace, old[:, :, metric_width + log_width:], atol=1e-5, rtol=1e-5):
        raise ValueError(f"trace statistics differ from reference for episode {episode}")


def build_episode(config, loader, raw, reference, encoder, episode):
    name = raw["episode_names"][episode]
    dataset, recording = name.split("_", 1)
    path = Path(config["dataset"]) / dataset / "data" / recording
    rows = torch.nonzero(raw["sample_idx"] == episode, as_tuple=True)[0]
    logs, stats = episode_observability(
        loader, path, raw["window_bounds"][rows], raw["service_vocab"],
        config["max_log_messages"], encoder,
    )
    validate_episode(raw, reference, episode, logs, stats)
    if bool(torch.count_nonzero(logs[~raw["service_mask"][rows]])):
        raise ValueError(f"logs refer to inactive services in episode {episode}")
    print(f"episode {episode}: {len(rows)} windows", flush=True)
    return logs, stats


def build(config: dict):
    output = Path(config["observability_output"])
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite {output} or {temporary}")
    raw_path = Path(config["raw_output"])
    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    reference = torch.load(config["reference_cache"], map_location="cpu", weights_only=False)
    torch.set_num_threads(config["cpu_threads"])
    snapshot = Path(snapshot_download(config["log_model"], local_files_only=True))
    encoder = SBERTLogEncoder(model_name=str(snapshot), device=config["device"])
    loader = EADROLoader(config["dataset"])
    logs, stats = [], []
    for episode in range(len(raw["episode_names"])):
        episode_logs, episode_stats = build_episode(config, loader, raw, reference, encoder, episode)
        logs.append(episode_logs)
        stats.extend(episode_stats)
    torch.save({
        "logs": torch.cat(logs), "trace_stats": stats,
        "raw_sha256": sha256_file(raw_path),
        "log_model": config["log_model"],
        "max_log_messages": config["max_log_messages"],
        "log_model_sha256": sha256_file(snapshot / "model.safetensors"),
    }, temporary)
    temporary.replace(output)
    print(f"saved {output}: {len(stats)} windows", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    build(json.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
