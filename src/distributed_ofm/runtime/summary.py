"""Run summary from the JSONL logs : rounds, bytes and link throughput.

Checks that bytes counted by edges, relay and cloud agree, and reports the
measured aggregate throughput next to the configured capacity: per second from
the relay's transmissions, and per round from the cloud's arrival times.

  python -m distributed_ofm.runtime.summary RUN_DIR [OTHER_RUN_DIR]

With two run directories it also compares their decisions (repeatability check).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from distributed_ofm.config import load_config


def load_events(run_dir: Path) -> list[dict]:
    events = []
    for path in sorted((run_dir / "logs").glob("*.jsonl")):
        events += [json.loads(line) for line in path.read_text().splitlines()]
    return events


def summarize_run(run_dir: Path) -> dict:
    cfg = load_config(run_dir / "config.json")
    events = load_events(run_dir)
    by = defaultdict(list)
    for e in events:
        by[(e["process"], e["event"])].append(e)
    edges = sorted({e["process"] for e in events if e["process"].startswith("edge")})

    sent = {p: sum(r["bytes"] for r in by[(p, "reply_sent")] + by[(p, "alarm_sent")]) for p in edges}
    relayed = defaultdict(int)
    for frame in by[("relay", "uplink")]:
        relayed[f"edge{frame['node']}"] += frame["bytes"]
    received = defaultdict(int)
    for r in by[("cloud", "reply_received")] + by[("cloud", "alarm_received")]:
        received[f"edge{r['node']}"] += r["bytes"]

    # measured throughput: bytes per whole second, spread over each frame's transmission
    per_second = defaultdict(float)
    for frame in by[("relay", "uplink")]:
        start, end, size = frame["start_ms"] / 1000, frame["end_ms"] / 1000, frame["bytes"]
        t = start
        while t < end:
            step = min(int(t) + 1, end)
            per_second[int(t)] += size * (step - t) / (end - start)
            t = step
    busy = [{"t_s": t, "bytes": round(b), "capacity": cfg.budget.rate_at(t)} for t, b in sorted(per_second.items())]

    replies = [r for r in by[("cloud", "reply_received")] if r["purpose"] == "routine"]
    escalation = [r for r in by[("cloud", "reply_received")] if r["purpose"] == "escalation"]
    drains = []  # cloud view: bytes of a round vs what the link could carry until its last arrival
    for request in by[("cloud", "round_request")]:
        arrived = [r for r in replies if r["round"] == request["round"]]
        if arrived:
            issue, last = request["t_ms"] / 1000, max(r["t_ms"] for r in arrived) / 1000
            total = sum(r["bytes"] for r in arrived)
            drains.append({"round": request["round"], "bytes": total, "seconds": round(last - issue, 3),
                           "capacity_bytes": round(cfg.budget.bytes_between(issue, last)),
                           "utilization": round(total / cfg.budget.bytes_between(issue, last), 3)})
    levels = defaultdict(set)  # (length, bits) actually sent, per purpose
    for p in edges:
        for r in by[(p, "reply_sent")]:
            levels[r["purpose"]] |= {(i[2], i[3]) for i in r["items"]}
    return {
        "switch": cfg.switch,
        "switch_check": {
            "levels_sent": {k: sorted(v) for k, v in sorted(levels.items())},
            "alarms_ignored_by_switch": sum(e.get("reason") == "switch" for e in by[("cloud", "alarm_ignored")]),
            "escalation_entries": {t: sum(e["trigger"] == t for e in by[("cloud", "escalation_enter")])
                                   for t in ("alarm", "round")},
            "escalation_widen": len(by[("cloud", "escalation_widen")]),
            "requested_modalities": sorted({m for e in by[("cloud", "escalation_request")]
                                            for m in e.get("modalities", ())}),
            "requested_service_sets": len({tuple(e["services"]) for e in by[("cloud", "escalation_request")]}),
        },
        "rounds": len(by[("cloud", "round_request")]),
        "rounds_paused": len(by[("cloud", "round_paused")]),
        "diagnoses": len(by[("cloud", "diagnosis")]),
        "replies": len(replies),
        "late_replies": sum(r["late"] for r in replies),
        "escalations": [{k: e[k] for k in ("t_ms", "trigger", "suspects")} for e in by[("cloud", "escalation_enter")]],
        "escalation_exits": [{k: e[k] for k in ("t_ms", "reason")} for e in by[("cloud", "escalation_exit")]],
        "escalation_requests": len(by[("cloud", "escalation_request")]),
        "escalation_replies": len(escalation),
        "late_escalation_replies": sum(r["late"] for r in escalation),
        "alarms": len(by[("cloud", "alarm_received")]),
        "local_checks": sum(len(by[(p, "local_check")]) for p in edges),
        "over_share": sum(r["bytes"] > r["budget_bytes"] for p in edges for r in by[(p, "reply_sent")]),
        "bytes": {p: {"sent": sent[p], "relayed": relayed[p], "received": received[p]} for p in edges},
        "bytes_consistent": all(sent[p] == relayed[p] == received[p] for p in edges),
        "max_measured_over_capacity": max((s["bytes"] / s["capacity"] for s in busy), default=0.0),
        "round_drains": drains,
        "throughput": busy,
    }


def decisions(run_dir: Path) -> list[tuple]:
    """What each edge sent: (node, purpose, round or request, window end, [(service, modality, length, bits)])."""
    out = []
    for e in load_events(run_dir):
        if e["event"] == "reply_sent":
            ref = e.get("round", e.get("request"))
            out.append((e["process"], e["purpose"], ref, e["window_end_ms"], [tuple(i) for i in e["items"]]))
    return sorted(out)


def compare_runs(a: Path, b: Path) -> dict:
    """Same decisions in both runs, and the largest difference in event times."""
    def times(run_dir):
        return {(e["process"], e["event"], e.get("round"), e.get("request"), e.get("node")): e["t_ms"]
                for e in load_events(run_dir)
                if e["event"] in ("round_request", "escalation_request", "reply_sent", "reply_received")}
    ta, tb = times(a), times(b)
    worst: dict[str, int] = defaultdict(int)
    for key in ta.keys() & tb.keys():
        worst[key[1]] = max(worst[key[1]], abs(ta[key] - tb[key]))
    return {
        "same_decisions": decisions(a) == decisions(b),
        "same_events": ta.keys() == tb.keys(),
        "max_time_difference_ms": dict(worst),
    }


if __name__ == "__main__":
    runs = [Path(arg) for arg in sys.argv[1:]]
    report = {str(r): {k: v for k, v in summarize_run(r).items() if k != "throughput"} for r in runs}
    if len(runs) == 2:
        report["comparison"] = compare_runs(*runs)
    print(json.dumps(report, indent=2))
