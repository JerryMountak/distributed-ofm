"""Data diagnostics for the edge detector: fault inventory, per-type metric
separability (defines the in-scope set), workload shift and label noise."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.edge.detector import FeatureConfig, MetricDetector, ServiceSequence
from distributed_ofm.edge.detector_training.data import (
    EpisodeWindows,
    build_windows,
    ticks,
    fault_ticks,
    window_fault_types,
)

METRIC_NAMES = [
    "cpu_usage_system",
    "cpu_usage_total",
    "cpu_usage_user",
    "memory_usage",
    "memory_working_set",
    "rx_bytes",
    "tx_bytes",
]
SEPARABILITY_CUTOFF = 0.8
MIN_PREFAULT_S = 300
N_FOLDS = 6
OUTPUT_PATH = PROJECT_ROOT / "results" / "edge_detector_diagnostics.json"


def fault_inventory(episodes: list[EpisodeWindows]) -> dict:
    rows, counts = [], Counter()
    for episode in episodes:
        for fault in episode.faults:
            ticks = fault_ticks(episode, fault)
            if not len(ticks):
                continue
            counts[fault.fault_type] += 1
            rows.append(
                {
                    "episode": episode.episode_id,
                    "type": fault.fault_type,
                    "service": fault.service,
                    "start_s": float(fault.start_ts - episode.starts[0]),
                    "end_s": float(fault.end_ts - episode.starts[0]),
                    "ticks": [int(ticks.min()), int(ticks.max())],
                }
            )
    return {
        "periods_in_episodes": rows,
        "counts": dict(counts),
        "fault_free_episodes": [e.episode_id for e in episodes if not e.faults or not e.active_faults.any()],
    }


def _own_baseline(episode: EpisodeWindows, service: str) -> tuple[np.ndarray, np.ndarray, str]:
    labels = episode.labels[service]
    windows = episode.windows[service]
    first = int(np.argmax(labels)) if labels.any() else len(labels)
    if first >= ticks(episode, MIN_PREFAULT_S):
        base, source = windows[:first], "pre-fault"
    else:
        base, source = windows[labels == 0], "all non-fault windows"
    flat = base.reshape(-1, base.shape[-1]).astype(np.float64)
    return flat.mean(0), np.maximum(flat.std(0), 1e-6), source


def type_separability(episodes: list[EpisodeWindows]) -> dict:
    pos, neg = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    sources: Counter = Counter()
    mixed = 0
    for episode in episodes:
        types = window_fault_types(episode)
        for service, kinds in types.items():
            present = set(kinds) - {""}
            if not present:
                continue
            mu, sd, source = _own_baseline(episode, service)
            z = (episode.windows[service].mean(1) - mu) / sd  # [N, M]
            for fault_type in present:
                sources[(fault_type, source)] += 1
                is_pos = kinds == fault_type
                is_neg = episode.labels[service] == 0
                for m in range(z.shape[1]):
                    pos[fault_type][m].append(z[is_pos, m])
                    neg[fault_type][m].append(z[is_neg, m])
            mixed += int(
                sum(
                    1
                    for index in np.flatnonzero(episode.labels[service])
                    if len(
                        {
                            f.fault_type
                            for f in episode.faults
                            if f.service == service
                            and episode.starts[index] < f.end_ts
                            and episode.ends[index] > f.start_ts
                        }
                    )
                    > 1
                )
            )
    result = {}
    for fault_type in sorted(pos):
        per_metric = {}
        for m, name in enumerate(METRIC_NAMES):
            p, n = np.concatenate(pos[fault_type][m]), np.concatenate(neg[fault_type][m])
            auc = float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))
            per_metric[name] = {"auroc": auc, "separability": max(auc, 1 - auc), "direction": "up" if auc >= 0.5 else "down"}
        best = max(per_metric, key=lambda k: per_metric[k]["separability"])
        result[fault_type] = {
            "n_fault_windows": int(sum(len(x) for x in pos[fault_type][0])),
            "n_normal_windows": int(sum(len(x) for x in neg[fault_type][0])),
            "per_metric": per_metric,
            "best_metric": best,
            "best_auroc": per_metric[best]["separability"],
            "in_scope": per_metric[best]["separability"] >= SEPARABILITY_CUTOFF,
        }
    return {
        "cutoff": SEPARABILITY_CUTOFF,
        "baseline": "service's own pre-fault windows when >= %d s of them exist, else its non-fault windows (same episode)"
        % MIN_PREFAULT_S,
        "baseline_source_counts": {f"{k[0]}|{k[1]}": v for k, v in sources.items()},
        "windows_overlapping_two_fault_types": mixed,
        "types": result,
    }


def workload_shift(episodes: list[EpisodeWindows]) -> dict:
    services = sorted({s for e in episodes for s in e.windows})
    stats = {}
    for service in services:
        normal = np.concatenate(
            [e.windows[service][e.labels[service] == 0].reshape(-1, 7) for e in episodes if service in e.windows]
        ).astype(np.float64)
        stats[service] = (normal.mean(0), np.maximum(normal.std(0), 1e-6))
    per_episode = []
    for episode in episodes:
        mean_z, std_ratio = [], []
        for service, W in episode.windows.items():
            normal = W[episode.labels[service] == 0]
            if not len(normal):
                continue
            mu, sd = stats[service]
            flat = normal.reshape(-1, 7).astype(np.float64)
            mean_z.append((flat.mean(0) - mu) / sd)
            std_ratio.append(flat.std(0) / sd)
        mean_z, std_ratio = np.abs(np.asarray(mean_z)), np.asarray(std_ratio)
        per_episode.append(
            {
                "episode": episode.episode_id,
                "name": episode.name[:6],
                "fault_free": not bool(episode.active_faults.any()),
                "median_abs_mean_z": float(np.median(mean_z)),
                "p90_abs_mean_z": float(np.percentile(mean_z, 90)),
                "share_abs_mean_z_gt_1": float((mean_z > 1).mean()),
                "median_std_ratio": float(np.median(std_ratio)),
                "per_metric_median_abs_mean_z": {
                    n: float(np.median(mean_z[:, i])) for i, n in enumerate(METRIC_NAMES)
                },
            }
        )
    return {"global_baseline": "per-service mean/std over all label-0 windows of all episodes", "episodes": per_episode}


def folds(episodes: list[EpisodeWindows]) -> list[list[int]]:
    return [[e.episode_id for e in episodes if e.episode_id % N_FOLDS == k] for k in range(N_FOLDS)]


def label_noise(episodes: list[EpisodeWindows], separability: dict) -> dict:
    in_scope = {t for t, v in separability["types"].items() if v["in_scope"]}
    scores = {e.episode_id: {} for e in episodes}
    for held in folds(episodes):
        train = [
            ServiceSequence(s, e.windows[s], e.labels[s])
            for e in episodes
            if e.episode_id not in held
            for s in sorted(e.windows)
        ]
        detector = MetricDetector(features=FeatureConfig(mode="global")).fit(train)
        for i in held:
            e = episodes[i]
            scores[i] = {s: detector.score_sequence(ServiceSequence(s, e.windows[s], e.labels[s])) for s in sorted(e.windows)}
    groups = defaultdict(list)
    for e in episodes:
        types = window_fault_types(e)
        for s in e.windows:
            for t, kind in enumerate(types[s]):
                key = kind if kind else ("normal" if e.labels[s][t] == 0 else "other")
                groups[key].append(scores[e.episode_id][s][t])
    normal = np.asarray(groups["normal"])

    def auc(a, b):
        return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))

    per_type = {k: {"n": len(v), "auroc_vs_normal": auc(v, normal)} for k, v in groups.items() if k not in {"normal", "other"}}
    ins = np.concatenate([groups[t] for t in in_scope]) if in_scope else np.array([])
    outs_keys = [k for k in per_type if k not in in_scope]
    outs = np.concatenate([groups[t] for t in outs_keys]) if outs_keys else np.array([])
    return {
        "scores": "current all-faults forest, out-of-fold over %d episode folds (episode_id %% %d)" % (N_FOLDS, N_FOLDS),
        "per_type": per_type,
        "in_scope_vs_normal": auc(ins, normal) if len(ins) else None,
        "out_of_scope_vs_normal": auc(outs, normal) if len(outs) else None,
        "in_scope_vs_out_of_scope": auc(ins, outs) if len(ins) and len(outs) else None,
        "n_in_scope": int(len(ins)),
        "n_out_of_scope": int(len(outs)),
        "n_normal": int(len(normal)),
        "mean_score": {k: float(np.mean(v)) for k, v in groups.items()},
    }


def run() -> dict:
    episodes, _ = build_windows()
    separability = type_separability(episodes)
    report = {
        "inventory": fault_inventory(episodes),
        "separability": separability,
        "workload_shift": workload_shift(episodes),
        "label_noise": label_noise(episodes, separability),
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    report = run()
    inv = report["inventory"]
    print("fault counts (periods inside episodes):", inv["counts"])
    print("fault-free episodes:", inv["fault_free_episodes"])
    sep = report["separability"]
    print(f"\nseparability (two-sided AUROC), cutoff {sep['cutoff']}; baseline: {sep['baseline']}")
    print("windows overlapping two fault types:", sep["windows_overlapping_two_fault_types"])
    for t, v in sep["types"].items():
        pm = ", ".join(f"{k}={x['separability']:.3f}{'+' if x['direction'] == 'up' else '-'}" for k, x in v["per_metric"].items())
        print(f"{t:14s} n={v['n_fault_windows']}/{v['n_normal_windows']} best={v['best_metric']} {v['best_auroc']:.3f} in_scope={v['in_scope']}\n    {pm}")
    print("\nworkload shift:")
    for e in report["workload_shift"]["episodes"]:
        print(f"ep{e['episode']:2d} {e['name']} free={e['fault_free']!s:5} med|z|={e['median_abs_mean_z']:.2f} p90={e['p90_abs_mean_z']:.2f} >1:{e['share_abs_mean_z_gt_1']:.2f} std-ratio={e['median_std_ratio']:.2f}")
    print("\nlabel noise:", json.dumps(report["label_noise"], indent=1))


if __name__ == "__main__":
    main()
