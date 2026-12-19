"""Train the edge detector for the runtime's check interval.

  python -m scripts.train_detector [--stride-s 15]
  python -m scripts.train_detector --fault-types network_delay,network_loss \
      --cap-per-hour 2 --output results/edge_detector_net_s15.joblib

Windows: 60 s raw metrics at the check interval (stride = De). Fault scope:
fault types whose best single raw metric separates fault from normal windows
(AUROC >= 0.8), measured on the training and validation episodes only. The
forest is trained on the training episodes; alarm thresholds and k-of-n are
selected on held-out training scores under a false-alarm cap of 3 per hour
of normal operation (the earlier cap of 50 per 1,000 one-minute ticks).
Durations in the feature config keep their earlier lengths in seconds.
The validation episodes give the report; the test split is not scored.
--fault-types trains a detector for a named fault family instead (positives:
those types; other fault windows dropped), e.g. the network-family detector.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.edge.detector import FeatureConfig
from distributed_ofm.edge.detector_training.data import build_windows
from distributed_ofm.edge.detector_training.diagnostics import type_separability
from distributed_ofm.edge.detector_training.evaluation import (
    Arm, evaluate, fit_arm, oof_scores, prepare, run_alarms, score_arm, select_alarm,
)

CACHE = PROJECT_ROOT / "data/features/eadro_trimodal_seed42_ws60_s15.pt"
RAW = PROJECT_ROOT / "data/features/eadro_detector_ws60_s15.pt"
OUTPUT = PROJECT_ROOT / "results/edge_detector_s15.joblib"
FALSE_ALARMS_PER_HOUR = 3.0
ROLLING_S, WARMUP_S = 600, 180  # rolling baseline span and warm-up (10 and 3 windows at stride 60)


def check_inputs(episodes, raw_path: Path) -> None:
    """The runtime feeds the detector from the raw detector windows; they must be the same data."""
    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    vocab = raw["service_vocab"]
    for episode in episodes:
        rows = np.flatnonzero(raw["sample_idx"].numpy() == episode.episode_id)
        for service, windows in episode.windows.items():
            ours = np.asarray(windows, dtype=np.float32)  # [N, T, M]
            theirs = raw["x"][rows, vocab[service]].numpy().transpose(0, 2, 1)  # [N, M, T] -> [N, T, M]
            if ours.shape != theirs.shape or not np.allclose(ours, theirs, rtol=1e-5, atol=1e-4):
                raise ValueError(f"detector windows differ from {raw_path} for {service}, episode {episode.episode_id}")


def window_rates(data, runs, ids) -> dict:
    """Service windows: healthy ones declared anomalous, in-scope faulty ones missed."""
    healthy = [0, 0]
    faulty = [0, 0]
    for i in ids:
        for service, run in runs[i].items():
            labels, keep = data[i].scope.labels[service], data[i].scope.keep[service]
            firing = run["firing"]
            normal = keep & (labels == 0)
            healthy[0] += int((firing & normal).sum())
            healthy[1] += int(normal.sum())
            fault = keep & (labels == 1)
            faulty[0] += int((~firing & fault).sum())
            faulty[1] += int(fault.sum())
    return {"healthy_service_windows_declared": healthy[0] / max(healthy[1], 1), "healthy_service_windows": healthy[1],
            "faulty_service_windows_missed": faulty[0] / max(faulty[1], 1), "faulty_service_windows": faulty[1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stride-s", type=int, default=15)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--fault-types", help="comma-separated fault family; default: derived scope")
    parser.add_argument("--cap-per-hour", type=float, default=FALSE_ALARMS_PER_HOUR)
    args = parser.parse_args()

    episodes, splits = build_windows(args.cache, args.stride_s)
    check_inputs(episodes, args.raw)
    train, val = splits["train"], splits["validation"]
    separability = type_separability([e for e in episodes if e.episode_id in set(train) | set(val)])
    scope = ({t for t, v in separability["types"].items() if v["in_scope"]} if args.fault_types is None
             else set(args.fault_types.split(",")))
    if not scope <= set(separability["types"]):
        raise ValueError(f"unknown fault types: {sorted(scope - set(separability['types']))}")
    if not scope:
        raise RuntimeError("no fault type is separable in the raw metrics")
    data = prepare(episodes, scope)
    features = FeatureConfig("rolling+global", rolling_n=round(ROLLING_S / args.stride_s),
                             warmup=round(WARMUP_S / args.stride_s))
    arm = Arm("in-scope forest, rolling+global", features)
    cap = args.cap_per_hour * 1000 * args.stride_s / 3600
    scores = oof_scores(arm, data, train, [])
    config, thresholds, selection = select_alarm(arm, data, train, scores, scope, cap_per_1000=cap)
    detector = fit_arm(arm, data, train, [])
    detector.configure_alarm(config, thresholds)

    runs = run_alarms({i: score_arm(arm, detector, data[i], []) for i in val}, thresholds, config)
    result = evaluate(data, runs, val, scope, full=False)
    validation = {
        "episodes": val,
        "in_scope_periods": result["periods"],
        "detected_lenient": result["lenient"],
        "detected_strict": result["strict"],
        "first_alarm_mean_s": None if result["ttfa_mean_ticks"] is None else result["ttfa_mean_ticks"] * args.stride_s,
        "false_alarm_ticks_per_hour_all_normal":
            (result["tick_false_alarms"]["all_normal"]["per_1000"] or 0.0) * 3600 / (1000 * args.stride_s),
        **window_rates(data, runs, val),
    }
    manifest = {
        "stride_s": args.stride_s,
        "window_s": 60,
        "train_episodes": train,
        "scope_episodes": sorted(set(train) | set(val)),
        "in_scope_fault_types": sorted(scope),
        "scope_rule": "derived (best single-metric AUROC >= 0.8)" if args.fault_types is None else "given",
        "scope_best_auroc": {t: v["best_auroc"] for t, v in separability["types"].items()},
        "feature_config": asdict(features),
        "alarm_config": asdict(config),
        "alarm_selection": {k: v for k, v in selection.items() if k != "candidates"},
        "false_alarm_cap_per_hour": args.cap_per_hour,
        "validation": validation,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"detector": detector, "manifest": manifest}, args.output)
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    print(json.dumps({k: manifest[k] for k in ("in_scope_fault_types", "scope_best_auroc", "alarm_config",
                                               "validation")}, indent=2, default=float))


if __name__ == "__main__":
    main()
