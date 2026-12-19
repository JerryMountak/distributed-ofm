"""Rebuild unnormalized metric windows for the edge detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from distributed_ofm.data.metric_windows import detector_windows, make_windows, metric_arrays
from distributed_ofm.data.trimodal_cache import dataset_sha256, sha256_file
from distributed_ofm.edge.data.loaders.eadro import EADROLoader


def build_episode(config, raw, loader, episode):
    dataset, recording = raw["episode_names"][episode].split("_", 1)
    path = Path(config["dataset"]) / dataset / "data" / recording
    metrics = loader._load_metrics(str(path))
    timestamps, values = metric_arrays(metrics, raw["service_vocab"])
    normalized, bounds = make_windows(timestamps, values, raw["window_seconds"], raw["stride_seconds"])
    rows = torch.nonzero(raw["sample_idx"] == episode, as_tuple=True)[0]
    if not torch.equal(bounds, raw["window_bounds"][rows]) or not torch.allclose(
        normalized, raw["x"][rows], atol=1e-6, rtol=1e-6
    ):
        raise ValueError(f"source metrics differ from raw cache in episode {episode}")
    result = detector_windows(timestamps, values, bounds)
    print(f"episode {episode}: {len(result)} detector windows", flush=True)
    return result


def build(config):
    output = Path(config["detector_output"])
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite {output} or {temporary}")
    torch.set_num_threads(config["cpu_threads"])
    raw_path = Path(config["raw_output"])
    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    if dataset_sha256(Path(config["dataset"])) != raw["dataset_sha256"]:
        raise ValueError("dataset differs from the raw cache")
    loader = EADROLoader(config["dataset"])
    windows = [
        build_episode(config, raw, loader, episode)
        for episode in range(len(raw["episode_names"]))
    ]
    torch.save({
        "x": torch.cat(windows), "sample_idx": raw["sample_idx"],
        "service_vocab": raw["service_vocab"], "window_bounds": raw["window_bounds"],
        "metric_scale": "raw", "source_raw_sha256": sha256_file(raw_path),
    }, temporary)
    temporary.replace(output)
    print(f"saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    build(json.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
