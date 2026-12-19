"""Data checks before any experiment (counts only; no model is scored).

  python -m scripts.data_checks [--out results/data_checks.json]

- Fault injections per split, app and type; healthy time (outside every
  [t_f, fault end + W]).
- Per injection: healthy lead-in (since the previous fault ended, or since the
  episode's first full window) and recovery (until the next fault or the
  episode end).
- Services per app; root-cause service plus training-graph neighbours (the
  escalation request set) as a share of the app's active services.
- Size of one full routine round at every (length, bits) level.
Metric visibility per fault type is taken from the detector manifest
(train + validation separability).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import torch

from distributed_ofm.cloud.escalation.graph import dependency_graph
from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.edge.round_controller import LEVELS, REPLY_BASE
from distributed_ofm.protocol.messages import item_wire_size
from distributed_ofm.runtime.main import CACHE, DETECTOR

W_S = 60
NODES = 3
MODALITIES = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results/data_checks.json")
    args = parser.parse_args()
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    graph = dependency_graph(cache, "train")
    split_of = {e: s for s, eps in cache["split_episodes"].items() for e in eps}
    manifest = json.loads(DETECTOR.with_suffix(".manifest.json").read_text())

    injections, episodes, active_counts = [], [], defaultdict(list)
    for e, name in enumerate(cache["episode_names"]):
        rows = cache["sample_idx"] == e
        app = name.split()[0]
        bounds = cache["window_bounds"][rows]
        start, end = float(bounds[:, 0].min()), float(bounds[:, 1].max())
        first_window_end = float(bounds[:, 1].min())
        active = cache["service_mask"][rows]
        services = {int(i) for i in active.any(0).nonzero().flatten()}
        active_counts[app] += active.sum(1).tolist()
        faults = sorted(cache["injections"][e], key=lambda f: f["start"])
        healthy = (end - start) - sum(min(f["end"] + W_S, end) - max(f["start"], start) for f in faults)
        episodes.append({"episode": e, "split": split_of[e], "app": app, "duration_s": round(end - start),
                         "injections": len(faults), "healthy_s": round(healthy)})
        for k, f in enumerate(faults):
            root = f["root_service"]
            request = {root} | (graph[root] & services)
            injections.append({
                "episode": e, "split": split_of[e], "app": app, "service": f["service"], "type": f["type"],
                "duration_s": round(f["end"] - f["start"]),
                "lead_in_s": round(f["start"] - (faults[k - 1]["end"] if k else first_window_end)),
                "recovery_s": round((faults[k + 1]["start"] if k + 1 < len(faults) else end) - f["end"]),
                "previous_same_service": bool(k) and faults[k - 1]["service"] == f["service"],
                "request_set": len(request), "app_services": len(services),
            })

    def count(rows, key):
        return dict(sorted(Counter(key(r) for r in rows).items()))

    lead_thresholds = (0, W_S, 2 * W_S)
    splits = {}
    for split in ("train", "validation", "test"):
        inj = [i for i in injections if i["split"] == split]
        eps = [e for e in episodes if e["split"] == split]
        splits[split] = {
            "episodes": count(eps, lambda e: e["app"]),
            "injections": count(inj, lambda i: f"{i['app']}/{i['type']}"),
            "healthy_h": {app: round(sum(e["healthy_s"] for e in eps if e["app"] == app) / 3600, 2)
                          for app in sorted({e["app"] for e in eps})},
            "lead_in_at_least_s": {t: count([i for i in inj if i["lead_in_s"] >= t], lambda i: i["app"])
                                   for t in lead_thresholds},
        }

    apps = {}
    for app in sorted({i["app"] for i in injections}):
        inj = [i for i in injections if i["app"] == app]
        items = statistics.median(active_counts[app]) * MODALITIES
        apps[app] = {
            "services_active_median": statistics.median(active_counts[app]),
            "fault_duration_s": sorted({i["duration_s"] for i in inj}),
            "lead_in_s": sorted({i["lead_in_s"] for i in inj}),
            "recovery_s": sorted({i["recovery_s"] for i in inj}),
            "request_set_share": sorted({round(i["request_set"] / i["app_services"], 2) for i in inj}),
            "roots_without_neighbours": sum(i["request_set"] == 1 for i in inj) / len(inj),
            "round_items": items,
            "round_bytes": {f"{n}x{b}": int(NODES * REPLY_BASE + items * item_wire_size(n, b)) for n, b in LEVELS},
        }

    report = {
        "window_s": W_S,
        "metric_visible": {t: t in manifest["in_scope_fault_types"] for t in manifest["scope_best_auroc"]},
        "metric_separability_auroc": {t: round(v, 3) for t, v in manifest["scope_best_auroc"].items()},
        "splits": splits, "apps": apps, "episodes": episodes, "injections": injections,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("metric_visible", "splits", "apps")}, indent=2))


if __name__ == "__main__":
    main()
