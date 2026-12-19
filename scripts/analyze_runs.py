"""From run logs to the reported numbers: delay, success, bytes, encoder runs, edge time.

  python -m scripts.analyze_runs RUN_DIR [RUN_DIR ...] [--timeout-s 600] [--out results.json]

Per run: each ground-truth fault (run.json) with its delay to the first correct
diagnosis (it uses a window ending after t_f, declares the anomaly and
ranks the root cause first, and so do the next 2 diagnoses; there is one
diagnosis per routine round and per escalation request);
bytes and encoder executions split into routine and escalation (plus, with
live items, caller views on the edge site's network and MiniLM template runs);
edge processing time (detector, controller, projector, quantization; with live
items also statistics, Mantis and item z-scores) summed over nodes; escalations that started in healthy time, by trigger. Runs are grouped
by (switch, rate, Tr): success rate, median delay of successes, totals.

Check: bytes and encoder executions recomputed from the reply
logs equal each edge's own counters (its `stopped` event).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from distributed_ofm.config import load_config
from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.protocol import Modality
from distributed_ofm.runtime.summary import load_events

FOLLOWING = 2  # the next 2 diagnoses must agree with the first correct one


def run_label(run_dir: Path) -> str:
    """The run directory relative to the repository when it lies inside it."""
    path = Path(run_dir).resolve()
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def counted_diagnoses(events: list[dict]) -> list[dict]:
    """Diagnoses in time order (one per round and one per escalation request)."""
    return sorted((e for e in events if e["event"] == "diagnosis"), key=lambda e: e["t_ms"])


def correct_diagnosis(diagnoses: list[dict], service: int, t_f_ms: int, timeout_ms: int) -> int | None:
    """Time (ms) of the first correct diagnosis for a fault at t_f, or None.

    The first diagnosis must use evidence from after t_f: its newest input
    window ends after t_f, so a diagnosis of an earlier fault on the same
    service, or of a window from before the fault, cannot count. The next ones only have to agree.
    """
    ok = [d["anomaly"] is True and bool(d["top"]) and d["top"][0] == service for d in diagnoses]
    for i, d in enumerate(diagnoses):
        if d["t_ms"] < t_f_ms or (d["newest_window_end_ms"] or 0) <= t_f_ms:
            continue
        if d["t_ms"] > t_f_ms + timeout_ms:
            break
        if all(ok[i:i + FOLLOWING + 1]) and len(ok[i:i + FOLLOWING + 1]) == FOLLOWING + 1:
            return d["t_ms"]
    return None


def check_counters(events: list[dict]) -> dict:
    """Bytes and encoder executions from reply/alarm logs vs each edge's own counters."""
    out = {}
    for stop in (e for e in events if e["event"] == "stopped" and e["process"].startswith("edge")):
        node = stop["process"]
        sent = [e for e in events if e["process"] == node and e["event"] in ("reply_sent", "alarm_sent")]
        runs = Counter(f"{Modality(i[1]).name.lower()}/{e['purpose']}"
                       for e in sent if e["event"] == "reply_sent" for i in e["items"])
        out[node] = {"bytes": sum(e["bytes"] for e in sent) == stop["bytes_sent"],
                     "encoder_runs": dict(runs) == stop["encoder_runs"]}
    return out


def analyze_run(run_dir: Path, timeout_s: float) -> dict:
    cfg = load_config(run_dir / "config.json")
    run = json.loads((run_dir / "run.json").read_text())
    events = load_events(run_dir)
    edge = [e for e in events if e["process"].startswith("edge")]
    diagnoses = counted_diagnoses([e for e in events if e["process"] == "cloud"])
    end_ms = max(e["t_ms"] for e in events)
    faults = []
    for f in run["faults"]:
        if f["t_f_ms"] >= end_ms:
            continue
        t = correct_diagnosis(diagnoses, f["service"], f["t_f_ms"], round(1000 * timeout_s))
        faults.append({**f, "correct_ms": t, "delay_s": None if t is None else (t - f["t_f_ms"]) / 1000})

    bytes_by = Counter()
    encoder_runs = Counter()
    edge_ms = Counter()
    for e in edge:
        if e["event"] == "reply_sent":
            bytes_by[e["purpose"]] += e["bytes"]
            for item in e["items"]:
                encoder_runs[f"{e['purpose']}/{Modality(item[1]).name.lower()}"] += 1
            for part in ("controller_ms", "mantis_ms", "features_ms", "projector_ms", "quantize_ms"):
                edge_ms[part.removesuffix("_ms")] += e.get(part, 0.0)
        elif e["event"] == "alarm_sent":
            bytes_by["alarm"] += e["bytes"]
        elif e["event"] == "live_stats":  # live items: statistics every window, caller views on the site network
            edge_ms["stats"] += e["stats_ms"]
            encoder_runs["stats/minilm_templates"] += e["minilm_runs"]
            bytes_by["edge_link"] += e["view_bytes"]
        elif e["event"] == "local_check":
            edge_ms["detector"] += e["detector_ms"]

    delivered = Counter()  # what reached the cloud before the run ended (sent bytes may still be queued)
    for e in events:
        if e["process"] == "cloud" and e["event"] == "reply_received":
            delivered[e["purpose"]] += e["bytes"]
        elif e["process"] == "cloud" and e["event"] == "alarm_received":
            delivered["alarm"] += e["bytes"]

    def healthy(t_ms: int) -> bool:  # outside [t_f, fault end + W] of every fault
        return all(not f["t_f_ms"] <= t_ms <= f["end_ms"] + 1000 * cfg.window_s for f in run["faults"])
    entries = [e for e in events if e["event"] == "escalation_enter"]
    healthy_s = sum(healthy(t) for t in range(0, end_ms, 1000))
    return {
        "run": run_label(run_dir), "episode": run["episode"], "case": run.get("case"), "switch": cfg.switch, "rate_bytes_per_s": cfg.budget.rate_bytes_per_s,
        "routine_interval_s": cfg.routine_interval_s, "duration_s": end_ms / 1000, "faults": faults,
        "bytes": dict(bytes_by), "bytes_delivered": dict(delivered), "encoder_runs": dict(encoder_runs),
        "edge_ms": {k: round(v, 1) for k, v in edge_ms.items()},
        "healthy_s": healthy_s,
        "healthy_escalations": dict(Counter(e["trigger"] for e in entries if healthy(e["t_ms"]))),
        "counters_match": check_counters(events),
    }


def summarize(runs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in runs:
        groups[(r["switch"] or "full", r["rate_bytes_per_s"], r["routine_interval_s"])].append(r)
    out = []
    for (switch, rate, tr), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        faults = [f for r in rs for f in r["faults"]]
        delays = [f["delay_s"] for f in faults if f["delay_s"] is not None]
        total = lambda key: dict(sum((Counter(r[key]) for r in rs), Counter()))  # noqa: E731
        healthy_h = sum(r["healthy_s"] for r in rs) / 3600
        out.append({
            "switch": switch, "rate_bytes_per_s": rate, "routine_interval_s": tr, "runs": len(rs),
            "faults": len(faults), "success_rate": len(delays) / len(faults) if faults else None,
            "median_delay_s": statistics.median(delays) if delays else None,
            "bytes": total("bytes"), "bytes_delivered": total("bytes_delivered"),
            "encoder_runs": total("encoder_runs"),
            "edge_ms": {k: round(v, 1) for k, v in total("edge_ms").items()},
            "healthy_escalations_per_hour": {k: round(v / healthy_h, 2) for k, v in total("healthy_escalations").items()}
            if healthy_h else {},
            "counters_match": all(all(c.values()) for r in rs for c in r["counters_match"].values()),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--timeout-s", type=float, default=600.0, help="how long after t_f a correct diagnosis is searched for")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = [analyze_run(r, args.timeout_s) for r in args.runs]
    report = {"timeout_s": args.timeout_s, "groups": summarize(runs), "runs": runs}
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["groups"], indent=2))


if __name__ == "__main__":
    main()
