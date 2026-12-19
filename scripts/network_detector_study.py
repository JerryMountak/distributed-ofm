"""Network-family detector study (docs/edge_detector.md; criteria fixed before the run).

  python -m scripts.network_detector_study

Runs the CPU detector and the network-family detector on the validation
episodes, combines them per service (alarm when either alarms) and checks
the acceptance rules. The test split is not scored.
"""

from __future__ import annotations

import json

import joblib
import numpy as np

from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.edge.detector import ServiceSequence, alarm_sequence
from distributed_ofm.edge.detector_training.data import build_windows, fault_ticks
from scripts.train_detector import CACHE

CPU = PROJECT_ROOT / "results/edge_detector_s15.joblib"
NET = PROJECT_ROOT / "results/edge_detector_net_s15.joblib"
OUTPUT = PROJECT_ROOT / "results/network_detector_study.json"
NETWORK = {"network_delay", "network_loss"}
CAP_PER_HOUR = 3.0  # rule 2
WITHIN_S = 60.0  # rule 3
MIN_SHARE = 1 / 3  # rule 3


def firing(detector, episode) -> dict[str, np.ndarray]:
    layer = detector.alarm_layer
    out = {}
    for service, windows in episode.windows.items():
        raw = detector.score_sequence(ServiceSequence(service, windows, np.zeros(len(windows), int)))
        out[service] = alarm_sequence(raw, layer.thresholds[service], layer.config)[0]
    return out


def first_alarm(episode, fault, on: np.ndarray, notice: bool = False) -> float | None:
    """Seconds from t_f to the end of the first firing window that overlaps the fault.
    notice: only an alarm that rises during the fault (one already on at t_f sends no notice)."""
    ticks = fault_ticks(episode, fault)
    if notice:
        on = np.diff(np.r_[0, on.astype(int)]) == 1
    hit = ticks[on[ticks]]
    return float(episode.ends[hit[0]] - fault.start_ts) if len(hit) else None


def summary(delays: list[float | None]) -> dict:
    got = [d for d in delays if d is not None]
    return {"periods": len(delays), "alarmed": len(got),
            f"within_{WITHIN_S:.0f}s": sum(d <= WITHIN_S for d in got),
            "delay_s": {"median": float(np.median(got)), "min": min(got), "max": max(got)} if got else None}


def main() -> None:
    episodes, splits = build_windows(CACHE, 15)
    cpu, net = joblib.load(CPU), joblib.load(NET)
    stride = 15.0
    normal_ticks = 0
    false_ticks = {"cpu": 0, "network": 0, "combined": 0}
    notices = {"cpu": 0, "network": 0, "combined": 0}
    delays: dict[str, dict[str, list]] = {}
    runs_without_fault = 0
    for episode in (e for e in episodes if e.episode_id in splits["validation"]):
        fire = {"cpu": firing(cpu["detector"], episode), "network": firing(net["detector"], episode)}
        fire["combined"] = {s: fire["cpu"][s] | fire["network"][s] for s in episode.windows}
        normal = ~episode.active_faults
        normal_ticks += int(normal.sum())
        for name, per_service in fire.items():
            any_firing = np.any(list(per_service.values()), axis=0)
            false_ticks[name] += int((any_firing & normal).sum())
            for on in per_service.values():
                rose = np.diff(np.r_[0, on.astype(int)]) == 1
                notices[name] += int((rose & normal).sum())
        for service, on in fire["network"].items():
            edges = np.diff(np.r_[0, on.astype(int), 0])
            own = [f for f in episode.faults if f.service == service and len(fault_ticks(episode, f))]
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1, strict=True):
                if not any(set(fault_ticks(episode, f)) & set(range(start, end + 1)) for f in own):
                    runs_without_fault += 1
        any_combined = np.any(list(fire["combined"].values()), axis=0)
        for fault in episode.faults:
            if not len(fault_ticks(episode, fault)):  # the fault list covers every episode of the system
                continue
            group = delays.setdefault(fault.fault_type, {"service": [], "service_notice": [], "any_service": [],
                                                         "cpu_detector": []})
            group["service_notice"].append(first_alarm(episode, fault, fire["combined"][fault.service], notice=True))
            group["service"].append(first_alarm(episode, fault, fire["combined"][fault.service]))
            group["any_service"].append(first_alarm(episode, fault, any_combined))
            group["cpu_detector"].append(first_alarm(episode, fault, fire["cpu"][fault.service]))

    hours = normal_ticks * stride / 3600
    per_type = {t: {k: summary(v) for k, v in g.items()} for t, g in sorted(delays.items())}
    net_service = [d for t in NETWORK for d in delays.get(t, {}).get("service", [])]
    notice = [d for t in NETWORK for d in delays.get(t, {}).get("service_notice", [])]
    share = sum(d is not None and d <= WITHIN_S for d in net_service) / max(len(net_service), 1)
    combined_rate = false_ticks["combined"] / hours
    result = {
        "validation_episodes": splits["validation"],
        "normal_hours": hours,
        "false_alarm_ticks_per_hour": {k: v / hours for k, v in false_ticks.items()},
        "notices_per_normal_hour": {k: v / hours for k, v in notices.items()},
        "network_alarm_runs_without_own_fault": runs_without_fault,
        "per_type": per_type,
        "network_manifest": {k: net["manifest"][k] for k in ("alarm_config", "alarm_selection", "validation")},
        "rules": {
            "1_cpu_detector_unchanged": cpu["manifest"]["validation"],
            "2_combined_false_alarm_ticks_per_hour": combined_rate,
            "2_pass": combined_rate <= CAP_PER_HOUR,
            "3_network_share_within_60s": share,
            "3_pass": share >= MIN_SHARE,
            "3_with_notice_share_within_60s": sum(d is not None and d <= WITHIN_S for d in notice) / max(len(notice), 1),
        },
    }
    result["adopt"] = result["rules"]["2_pass"] and result["rules"]["3_pass"]
    OUTPUT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps({k: result[k] for k in ("false_alarm_ticks_per_hour", "notices_per_normal_hour",
                                              "network_alarm_runs_without_own_fault", "per_type", "rules", "adopt")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
