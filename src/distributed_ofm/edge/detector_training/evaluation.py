"""Arms, alarm selection and metrics for the edge-detector evaluation.

Every arm produces raw per-service scores; the same calibrated alarm layer
turns them into alarms, and the same metrics are computed on the in-scope
fault periods only. Out-of-scope fault windows and their ambiguous
neighbourhood are dropped, never labeled.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from distributed_ofm.edge.detector import (
    AlarmConfig,
    FeatureConfig,
    MetricDetector,
    ServiceSequence,
    alarm_sequence,
    calibrate_thresholds,
    ewma,
)
from distributed_ofm.edge.detector_training.data import (
    EpisodeWindows,
    ScopedLabels,
    clean_normal_mask,
    fault_ticks,
    scoped_labels,
)

N_INNER_FOLDS = 5
FALSE_ALARM_CAP_PER_1000_NORMAL_TICKS = 50.0  # tick-level, any service, on all normal ticks
HI_PERCENTILES = (95.0, 98.0, 99.0, 99.5)
LO_PERCENTILES = (80.0, 90.0)
PERSISTENCE = ((1, 1), (2, 3), (2, 4), (3, 5))  # (k, n)
ALPHAS = (1.0, 0.5)


@dataclass(frozen=True)
class Arm:
    name: str
    features: FeatureConfig | None = FeatureConfig()
    hi_floor: float = 0.5  # score-unit floors of the calibrated thresholds
    lo_floor: float = 0.25


@dataclass
class EpisodeData:
    episode: EpisodeWindows
    scope: ScopedLabels

    def pool(self, service: str) -> np.ndarray:
        """Normal service windows that are kept (label 0, not dropped)."""
        return (self.scope.labels[service] == 0) & self.scope.keep[service]


def prepare(episodes: list[EpisodeWindows], in_scope: set[str]) -> dict[int, EpisodeData]:
    return {e.episode_id: EpisodeData(e, scoped_labels(e, in_scope)) for e in episodes}


# ---- arms ---------------------------------------------------------------
def _sequences(data: EpisodeData) -> list[ServiceSequence]:
    """Per-service windows with in-scope labels; out-of-scope fault windows are dropped."""
    episode = data.episode
    return [
        ServiceSequence(s, episode.windows[s], data.scope.labels[s], data.scope.keep[s])
        for s in sorted(episode.windows)
    ]


def fit_arm(arm: Arm, data: dict[int, EpisodeData], ids: list[int], metrics: list[int]):
    sequences = [seq for i in ids for seq in _sequences(data[i])]
    return MetricDetector(features=arm.features).fit(sequences)


def score_arm(arm: Arm, model, data: EpisodeData, metrics: list[int]) -> dict[str, np.ndarray]:
    return {seq.service: model.score_sequence(seq) for seq in _sequences(data)}


def oof_scores(
    arm: Arm, data: dict[int, EpisodeData], ids: list[int], metrics: list[int]
) -> dict[int, dict[str, np.ndarray]]:
    """Held-out scores for each episode from leave-episodes-out folds over ids."""
    ids = sorted(ids)
    k = min(N_INNER_FOLDS, len(ids))
    scores: dict[int, dict[str, np.ndarray]] = {}
    for fold in range(k):
        held = [i for index, i in enumerate(ids) if index % k == fold]
        model = fit_arm(arm, data, [i for i in ids if i not in held], metrics)
        for i in held:
            scores[i] = score_arm(arm, model, data[i], metrics)
    return scores


# ---- alarms ---------------------------------------------------------------
def alarm_configs(arm: Arm) -> list[AlarmConfig]:
    return [
        AlarmConfig(hi, lo, k, n, alpha, arm.hi_floor, arm.lo_floor)
        for hi, lo, (k, n), alpha in itertools.product(
            HI_PERCENTILES, LO_PERCENTILES, PERSISTENCE, ALPHAS
        )
    ]


def thresholds_for(
    data: dict[int, EpisodeData],
    scores: dict[int, dict[str, np.ndarray]],
    ids: list[int],
    config: AlarmConfig,
) -> dict[str, tuple[float, float]]:
    streams = [(s, scores[i][s], data[i].pool(s)) for i in ids for s in scores[i]]
    return calibrate_thresholds(streams, config)


def run_alarms(
    scores: dict[int, dict[str, np.ndarray]],
    thresholds: dict[str, tuple[float, float]],
    config: AlarmConfig,
) -> dict[int, dict[str, dict[str, np.ndarray]]]:
    runs = {}
    for i, per_service in scores.items():
        runs[i] = {}
        for service, raw in per_service.items():
            firing, rose = alarm_sequence(raw, thresholds[service], config)
            runs[i][service] = {
                "raw": raw,
                "smoothed": ewma(raw, config.alpha),
                "firing": firing,
                "rose": rose,
            }
    return runs


# ---- metrics --------------------------------------------------------------
def _average_rank(scores: dict[str, float], target: str) -> float:
    value = scores[target]
    greater = sum(v > value for v in scores.values())
    tied = sum(v == value for v in scores.values())
    return 1.0 + greater + (tied - 1) / 2


def _harmonic(n: int) -> float:
    return sum(1 / r for r in range(1, n + 1))


def _localization(ranks: list[float], counts: list[int]) -> dict:
    if not ranks:
        return {"n": 0, "top1": None, "top3": None, "mrr": None, "chance_top1": None, "chance_top3": None, "chance_mrr": None}
    return {
        "n": len(ranks),
        "top1": float(np.mean([r <= 1 for r in ranks])),
        "top3": float(np.mean([r <= 3 for r in ranks])),
        "mrr": float(np.mean([1 / r for r in ranks])),
        "chance_top1": float(np.mean([1 / c for c in counts])),
        "chance_top3": float(np.mean([min(3, c) / c for c in counts])),
        "chance_mrr": float(np.mean([_harmonic(c) / c for c in counts])),
    }


def _candidates(data: EpisodeData, tick: int, target: str) -> list[str]:
    """Services that can be ranked at a tick: kept normal ones plus the target."""
    scope = data.scope
    return [
        s
        for s in sorted(data.episode.windows)
        if s == target or (scope.keep[s][tick] and scope.labels[s][tick] == 0)
    ]


def _rate(count: int, total: int) -> float | None:
    return 1000 * count / total if total else None


def evaluate(
    data: dict[int, EpisodeData],
    runs: dict[int, dict[str, dict[str, np.ndarray]]],
    ids: list[int],
    in_scope: set[str],
    full: bool = True,
) -> dict:
    periods, alarm_runs = [], []
    tick_fa = {"fault_free": [0, 0], "clean": [0, 0], "all_normal": [0, 0]}
    svc_fa = {"fault_free": [0, 0], "all_normal": [0, 0]}
    loc_ranks, loc_counts, all_ranks, all_counts = [], [], [], []
    y_true, y_score = [], []
    for i in ids:
        item, run = data[i], runs[i]
        episode, scope = item.episode, item.scope
        services = sorted(run)
        n = len(episode.starts)
        firing_any = np.any([run[s]["firing"] for s in services], axis=0)
        fault_free = not bool(episode.active_faults.any())
        for key, mask in (
            ("fault_free", np.full(n, fault_free)),
            ("clean", clean_normal_mask(episode)),
            ("all_normal", ~episode.active_faults),
        ):
            tick_fa[key][0] += int((firing_any & mask).sum())
            tick_fa[key][1] += int(mask.sum())
        for s in services:
            pool = item.pool(s)
            svc_fa["all_normal"][0] += int((run[s]["firing"] & pool).sum())
            svc_fa["all_normal"][1] += int(pool.sum())
            if fault_free:
                svc_fa["fault_free"][0] += int((run[s]["firing"] & pool).sum())
                svc_fa["fault_free"][1] += int(pool.sum())
            keep = scope.keep[s]
            y_true.append(scope.labels[s][keep])
            y_score.append(run[s]["raw"][keep])

        in_scope_periods = []
        for fault in episode.faults:
            ticks = fault_ticks(episode, fault)
            if fault.fault_type not in in_scope or not len(ticks) or fault.service not in run:
                continue
            in_scope_periods.append(ticks)
            target = run[fault.service]
            onset = int(ticks[0])
            fired = ticks[target["firing"][ticks]]
            rises = ticks[target["rose"][ticks]]
            any_ticks = ticks[firing_any[ticks]]
            record = {
                "episode": episode.name,
                "episode_id": i,
                "type": fault.fault_type,
                "service": fault.service,
                "onset": onset,
                "n_ticks": int(len(ticks)),
                "lenient": bool(len(fired)),
                "strict": bool(len(rises)),
                "any_lenient": bool(len(any_ticks)),
                "any_strict": any(bool(run[s]["rose"][ticks].any()) for s in services),
                "ttfa": int(fired[0] - onset) if len(fired) else None,
                "latched_at_onset": bool(onset > 0 and target["firing"][onset - 1]),
            }
            if len(any_ticks):
                first = int(any_ticks[0])
                cands = _candidates(item, first, fault.service)
                score = {s: float(run[s]["smoothed"][first]) for s in cands}
                record["first_alarm_rank"] = _average_rank(score, fault.service)
                record["first_alarm_candidates"] = len(cands)
                loc_ranks.append(record["first_alarm_rank"])
                loc_counts.append(len(cands))
            periods.append(record)

        for s in services:
            firing = run[s]["firing"]
            edges = np.diff(np.r_[0, firing.astype(int), 0])
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1, strict=True):
                own = bool(np.any(scope.labels[s][start : end + 1] == 1))
                alarm_runs.append(
                    {
                        "episode": episode.name,
                        "service": s,
                        "start": int(start),
                        "end": int(end),
                        "length": int(end - start + 1),
                        "in_scope_periods": sum(
                            bool(np.any((p >= start) & (p <= end))) for p in in_scope_periods
                        ),
                        "own_fault": own,
                        "tail_ticks": int((firing[start : end + 1] & item.pool(s)[start : end + 1]).sum()),
                    }
                )

        if full:
            for s in services:
                for tick in np.flatnonzero(scope.labels[s] == 1):
                    cands = _candidates(item, int(tick), s)
                    all_ranks.append(
                        _average_rank({c: float(run[c]["raw"][tick]) for c in cands}, s)
                    )
                    all_counts.append(len(cands))

    detected = [p for p in periods if p["lenient"]]
    ttfa = [p["ttfa"] for p in detected]
    by_type = {}
    for fault_type in sorted({p["type"] for p in periods}):
        group = [p for p in periods if p["type"] == fault_type]
        got = [p["ttfa"] for p in group if p["lenient"]]
        by_type[fault_type] = {
            "periods": len(group),
            "lenient": sum(p["lenient"] for p in group),
            "strict": sum(p["strict"] for p in group),
            "mean_ttfa_ticks": float(np.mean(got)) if got else None,
        }
    result = {
        "periods": len(periods),
        "lenient": len(detected),
        "strict": sum(p["strict"] for p in periods),
        "any_service_lenient": sum(p["any_lenient"] for p in periods),
        "any_service_strict": sum(p["any_strict"] for p in periods),
        "ttfa_mean_ticks": float(np.mean(ttfa)) if ttfa else None,
        "ttfa_median_ticks": float(np.median(ttfa)) if ttfa else None,
        "latched_at_onset": sum(p["latched_at_onset"] for p in periods),
        "tick_false_alarms": {
            k: {"false_ticks": v[0], "ticks": v[1], "per_1000": _rate(*v)} for k, v in tick_fa.items()
        },
        "service_tick_false_alarms": {
            k: {"false_service_ticks": v[0], "service_ticks": v[1], "per_1000": _rate(*v)}
            for k, v in svc_fa.items()
        },
        "alarm_runs": {
            "count": len(alarm_runs),
            "mean_length": float(np.mean([r["length"] for r in alarm_runs])) if alarm_runs else 0.0,
            "max_length": max((r["length"] for r in alarm_runs), default=0),
            "multi_period": sum(r["in_scope_periods"] > 1 for r in alarm_runs),
            "without_own_fault": sum(not r["own_fault"] for r in alarm_runs),
            "tail_ticks": sum(r["tail_ticks"] for r in alarm_runs),
        },
        "by_type": by_type,
        "localization_first_alarm": _localization(loc_ranks, loc_counts),
    }
    if full:
        truth, score = np.concatenate(y_true), np.concatenate(y_score)
        result["window_auroc"] = float(roc_auc_score(truth, score)) if 0 < truth.sum() < len(truth) else None
        result["window_ap"] = float(average_precision_score(truth, score)) if truth.sum() else None
        result["positive_windows"] = int(truth.sum())
        result["scored_windows"] = int(len(truth))
        result["localization_all_fault_ticks"] = _localization(all_ranks, all_counts)
        result["period_details"] = periods
        result["alarm_run_details"] = alarm_runs
    return result


# ---- alarm selection ------------------------------------------------------
def select_alarm(
    arm: Arm,
    data: dict[int, EpisodeData],
    ids: list[int],
    scores: dict[int, dict[str, np.ndarray]],
    in_scope: set[str],
    cap_per_1000: float = FALSE_ALARM_CAP_PER_1000_NORMAL_TICKS,
) -> tuple[AlarmConfig, dict[str, tuple[float, float]], dict]:
    """Choose (percentiles, k-of-n, alpha) on held-out training scores."""
    table = []
    for config in alarm_configs(arm):
        thresholds = thresholds_for(data, scores, ids, config)
        metrics = evaluate(data, run_alarms({i: scores[i] for i in ids}, thresholds, config), ids, in_scope, full=False)
        table.append((config, thresholds, metrics))

    def rate(item):
        return item[2]["tick_false_alarms"]["all_normal"]["per_1000"] or 0.0

    feasible = [t for t in table if rate(t) <= cap_per_1000]
    cap_met = bool(feasible)
    pool = feasible or [min(table, key=rate)]
    best = max(
        pool,
        key=lambda t: (
            t[2]["lenient"],
            t[2]["strict"],
            -rate(t),
            -(t[2]["ttfa_mean_ticks"] if t[2]["ttfa_mean_ticks"] is not None else 99),
        ),
    )
    summary = {
        "cap_per_1000_all_normal_ticks": cap_per_1000,
        "cap_met": cap_met,
        "selected_metrics": {k: best[2][k] for k in ("periods", "lenient", "strict", "ttfa_mean_ticks")}
        | {"all_normal_false_per_1000": rate(best)},
        "candidates": [
            {
                "config": vars(c),
                "lenient": m["lenient"],
                "strict": m["strict"],
                "periods": m["periods"],
                "all_normal_false_per_1000": rate((c, t, m)),
                "ttfa_mean_ticks": m["ttfa_mean_ticks"],
            }
            for c, t, m in table
        ],
    }
    return best[0], best[1], summary


# ---- protocols ------------------------------------------------------------
