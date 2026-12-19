"""Build 1 Hz EADRO metric windows at the configured stride."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from distributed_ofm.data.metric_windows import label_windows, make_windows, metric_arrays
from distributed_ofm.data.trimodal_cache import dataset_sha256, sha256_file
from distributed_ofm.edge.data.loaders.eadro import EADROLoader


def episode_faults(loader, dataset_path: Path, recording: str):
    source = recording.replace(".", ".fault-", 1) + ".json"
    manifest = json.loads((dataset_path / source).read_text(encoding="utf-8"))
    events = [
        event for event in loader._load_faults(str(dataset_path))
        if event.metadata["source_file"] == source
    ]
    if {event.fault_id for event in events} != {
        f"{source}:{index}" for index in range(len(manifest["faults"]))
    }:
        raise ValueError(f"fault loader did not read every injection in {source}")
    for event in events:
        recorded = manifest["faults"][int(event.fault_id.rsplit(":", 1)[1])]
        if (event.start_ts != float(recorded["start"])
                or event.end_ts != float(recorded["start"]) + float(recorded["duration"])
                or event.fault_type != recorded["fault"]):
            raise ValueError(f"fault loader changed injection {event.fault_id}")
    return sorted(events, key=lambda event: event.start_ts)


def validate_reference(windows, bounds, episode, reference, raw):
    rows = torch.nonzero(raw["sample_idx"] == episode, as_tuple=True)[0]
    reference_bounds = reference["window_bounds"][rows]
    positions = torch.searchsorted(bounds[:, 0].contiguous(), reference_bounds[:, 0].contiguous())
    if bool((positions >= len(bounds)).any()):
        raise ValueError(f"reference window is missing in episode {episode}")
    if not torch.equal(bounds[positions], reference_bounds):
        raise ValueError(f"window bounds differ from reference in episode {episode}")
    if not torch.allclose(windows[positions], raw["x"][rows], atol=1e-6, rtol=1e-6):
        difference = (windows[positions] - raw["x"][rows]).abs().max().item()
        raise ValueError(f"raw metric windows differ in episode {episode}: {difference}")


def build_episode(loader, root, name, services, types, size, stride):
    dataset, recording = name.split("_", 1)
    dataset_path = root / dataset / "data"
    metrics_path = dataset_path / recording / "metrics"
    if not metrics_path.is_dir() or not list(metrics_path.glob("*.csv")):
        raise ValueError(f"missing metrics for {name}")
    metrics = loader._load_metrics(str(metrics_path.parent))
    if {metric.metadata["service"] for metric in metrics} != {path.stem for path in metrics_path.glob("*.csv")}:
        raise ValueError(f"metric loader failed to read services for {name}")
    timestamps, values = metric_arrays(metrics, services)
    windows, bounds = make_windows(timestamps, values, size, stride)
    faults = episode_faults(loader, dataset_path, recording)
    labels, roots = label_windows(bounds, faults, services, types)
    events = [
        {"id": fault.fault_id, "start": fault.start_ts, "end": fault.end_ts,
         "type": fault.fault_type, "service": fault.service,
         "root_service": services.get(fault.service, -1)}
        for fault in faults
    ]
    return windows, bounds, labels, roots, events


def save_payload(payload, output: Path):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    torch.save(payload, temporary)
    temporary.replace(output)
    print(f"saved {output}: {len(payload['x'])} windows", flush=True)


def build(config: dict):
    output = Path(config["raw_output"])
    if output.exists() or output.with_suffix(output.suffix + ".tmp").exists():
        raise FileExistsError(f"refusing to overwrite {output} or its temporary file")
    root = Path(config["dataset"])
    reference = torch.load(config["reference_cache"], map_location="cpu", weights_only=False)
    raw = torch.load(config["reference_raw"], map_location="cpu", weights_only=False)
    if dataset_sha256(root) != reference["manifest"]["dataset_sha256"]:
        raise ValueError("dataset differs from the reference cache manifest")
    if raw["service_vocab"] != reference["service_vocab"] or raw["fault_types"] != reference["fault_types"]:
        raise ValueError("reference vocabularies differ")
    loader = EADROLoader(str(root))
    parts = {key: [] for key in ("x", "window_bounds", "anomaly_type", "root_cause_service", "sample_idx")}
    events = []
    for episode, name in enumerate(reference["episode_names"]):
        windows, bounds, labels, roots, faults = build_episode(
            loader, root, name, raw["service_vocab"], raw["fault_types"],
            config["window_seconds"], config["stride_seconds"],
        )
        validate_reference(windows, bounds, episode, reference, raw)
        for key, value in zip(
            ("x", "window_bounds", "anomaly_type", "root_cause_service", "sample_idx"),
            (windows, bounds, labels, roots, torch.full((len(windows),), episode)),
            strict=True,
        ):
            parts[key].append(value)
        events.append(faults)
        print(f"episode {episode}: {len(windows)} windows, {len(faults)} injections", flush=True)
    payload = {key: torch.cat(values) for key, values in parts.items()}
    payload.update({
        "episode_names": reference["episode_names"], "split_episodes": reference["split_episodes"],
        "service_vocab": raw["service_vocab"], "fault_types": raw["fault_types"],
        "injections": events, "window_seconds": config["window_seconds"],
        "stride_seconds": config["stride_seconds"],
        "dataset_sha256": reference["manifest"]["dataset_sha256"],
        "reference_raw_sha256": sha256_file(Path(config["reference_raw"])),
    })
    payload["service_mask"] = payload["x"].abs().sum(dim=(-1, -2)) > 0
    save_payload(payload, Path(config["raw_output"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    build(json.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
