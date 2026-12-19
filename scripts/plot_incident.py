"""Incident timeline of one run (Exp 1 figure), from its logs.

  python -m scripts.plot_incident RUN_DIR [--out FIG.pdf] [--span -15 58] [--span 104 142] [--short-labels]
                                   [--timeout-s 600]

A waterfall, as in a distributed-tracing view: one row per request for data, in time order, read
from top left to bottom right. A row's bar runs from the request to its last reply (blue for a
routine round, orange for an escalation request); a round then waits for its deadline (thin
line). The diagnosis made from the request sits at the end of its row, its marker showing the
verdict: healthy (hollow), uncertain (half filled), anomaly with the faulty service ranked first
(filled) or another service first (grey); a star marks the first correct diagnosis. Alarm notices
and skipped rounds (paused by an escalation) have rows of their own.

Shaded bands mark what the cloud is doing: routine rounds only (blue) or an escalation (orange).
A strip on top shows the uplink capacity; a red line marks the fault. The time axis is seconds
since the fault, shown only over the given spans (idle time between them is cut, and the cut is
marked). Rows are labelled with what they carry ("Escalation: faulty + 1 other service"), or with
--short-labels only numbered ("Round 1", "Request 2", "Alarm") for the paper text to describe.
A short text for the figure caption is written next to the figure (<out>.caption.txt); it is
taken from the events, so the figure describes whatever run it is given.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from distributed_ofm.config import load_config
from distributed_ofm.runtime.summary import load_events
from scripts.analyze_runs import correct_diagnosis, counted_diagnoses
from scripts.paper_style import FULL_IN, MUTED, SERIES, TEXT, use

BLUE, ORANGE, TEAL = (SERIES[i]["color"] for i in range(3))
RED = "#c0392b"
BAND = {"routine": "#edf4fd", "escalation": "#fdebe1"}
BAR = 0.5
# diagnosis verdicts: legend text and marker style
VERDICT = {
    "healthy": ("healthy", {"color": "white", "markeredgecolor": MUTED}),
    "uncertain": ("uncertain", {"color": MUTED, "fillstyle": "left", "markerfacecoloralt": "white",
                                "markeredgecolor": MUTED}),
    "right": ("anomaly, faulty service ranked first", {"color": TEAL, "markeredgecolor": TEAL}),
    "wrong": ("anomaly, another service ranked first", {"color": MUTED, "markeredgecolor": MUTED}),
}


def rate_text(rate: float) -> str:
    return f"{rate / 1000:.0f} kB/s" if rate >= 1000 else f"{rate:.0f} B/s"


def verdict(d: dict, root: int) -> str:
    if d["anomaly"]:
        return "right" if d["top"] and d["top"][0] == root else "wrong"
    return "uncertain" if d.get("uncertain") else "healthy"


def diagnosis_marker(kind: str) -> dict:
    return {"marker": "o", "markersize": 5, "markeredgewidth": 0.8, "linestyle": "none", **VERDICT[kind][1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--span", type=float, nargs=2, action="append",
                        help="a shown stretch of time, seconds since the fault (default: -15 58 and 104 142)")
    parser.add_argument("--short-labels", action="store_true", help="numbered row labels only")
    parser.add_argument("--timeout-s", type=float, default=600.0)
    args = parser.parse_args()
    spans = args.span or [(-15.0, 58.0), (104.0, 142.0)]
    lo, hi = spans[0][0], spans[-1][1]
    use()
    cfg = load_config(args.run / "config.json")
    run = json.loads((args.run / "run.json").read_text())
    by = defaultdict(list)
    for e in load_events(args.run):
        by[e["event"]].append(e)
    fault = run["faults"][0]
    t_f, root = fault["t_f_ms"] / 1000, fault["service"]
    x = lambda e: e["t_ms"] / 1000 - t_f  # noqa: E731  seconds since the fault injection
    shown = lambda t: any(a <= t <= b for a, b in spans)  # noqa: E731
    caption = [f"A {fault['type'].replace('_', ' ').replace('cpu', 'CPU')} fault on {fault['name']} starts at 0 s."]
    notes: list[tuple[float, str]] = []  # caption sentences after the fault, sorted by time at the end

    # rows, one per request for data (or alarm notice, or skipped round): (start, label, kind, end of data, diagnosis)
    diagnosis = {(d["trigger"], d["ref"]): d for d in by["diagnosis"]}
    rows = []
    replies, wanted = defaultdict(list), defaultdict(int)
    for e in by["reply_received"]:
        replies[(e["purpose"], e.get("round", e.get("request")))].append(e)
    for e in by["reply_sent"]:
        if e["purpose"] == "routine":
            wanted[e["round"]] += e.get("wanted", 0)
    for e in by["round_request"]:
        got = replies[("routine", e["round"])]
        items = sum(r["items"] for r in got)
        what = f"all {items} items" if items == wanted[e["round"]] else f"{items} of {wanted[e['round']]} items"
        end = max((x(r) for r in got), default=x(e))
        rows.append((x(e), f"Round: {what}", "round", end, diagnosis.get(("round", e["round"]))))
        if items < wanted[e["round"]] and x(e) > 0 and not any("items" in n for _, n in notes):
            notes.append((x(e), f"From {x(e):.0f} s routine rounds carry {items} of {wanted[e['round']]} items "
                                f"(every service's metrics first) and take {end - x(e):.0f} s to arrive."))
    for e in by["round_paused"]:
        rows.append((x(e), "Round: skipped", "skipped", x(e), None))
        notes.append((x(e), f"The routine round due at {x(e):.0f} s is skipped because an escalation is active."))
    for e in by["alarm_received"]:
        rows.append((x(e), "Alarm notice: " + ("faulty service" if e["service"] == root else "another service"),
                     "alarm", x(e), None))
    asked, sent = defaultdict(set), {}
    for e in by["escalation_request"]:
        asked[e["request"]].update(e["services"])
        sent.setdefault(e["request"], e)
    for request, e in sent.items():
        others = len(asked[request] - {root})
        what = " + ".join((["faulty"] if root in asked[request] else []) + ([f"{others} other"] if others else []))
        what += " service" + ("s" if others > 1 else "")
        got = replies[("escalation", request)]
        end = max((x(r) for r in got), default=e["deadline_ms"] / 1000 - t_f)
        rows.append((x(e), f"Escalation: {what}", "escalation", end, diagnosis.get(("escalation", request))))
    rows = [r for r in sorted(rows, key=lambda r: r[0]) if shown(r[0])]
    if args.short_labels:
        count = defaultdict(int)
        names = {"round": "Round", "skipped": "Round", "escalation": "Request", "alarm": "Alarm"}
        for i, (start, _, kind, end, d) in enumerate(rows):
            count[names[kind]] += 1
            rows[i] = (start, names[kind] + ("" if kind == "alarm" else f" {count[names[kind]]}"), kind, end, d)
    n = len(rows)
    uplink_y, top = n + 0.6, n - 0.2  # the uplink strip above the rows; shading and phase labels end at `top`

    fig, axes = plt.subplots(1, len(spans), figsize=(FULL_IN, 0.6 + 0.2 * n), sharey=True, squeeze=False,
                             width_ratios=[b - a for a, b in spans], gridspec_kw={"wspace": 0.04})
    axes = list(axes[0])
    t_ok = correct_diagnosis(counted_diagnoses(by["diagnosis"]), root, fault["t_f_ms"], round(1000 * args.timeout_s))
    t_ok = None if t_ok is None else t_ok / 1000 - t_f
    enters = [e for e in by["escalation_enter"] if e["process"] == "cloud"]
    exits = [e for e in by["escalation_exit"] if e["process"] == "cloud"]
    escalations = [(x(e), x(exits[i]) if i < len(exits) else hi) for i, e in enumerate(enters)]
    drop = cfg.budget.drop
    edges = [lo] + ([drop.start_s - t_f] if drop and lo < drop.start_s - t_f < hi else []) + [hi]
    seen = []

    for k, (ax, (a, b)) in enumerate(zip(axes, spans)):
        ax.set_xlim(a, b)
        ax.set_ylim(-0.7, uplink_y + 0.9)
        ax.grid(False)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

        # phases: escalations orange, routine rounds only blue
        cuts = [lo] + [t for s in escalations for t in s] + [hi]
        for i, (p, q) in enumerate(zip(cuts, cuts[1:])):
            kind = "escalation" if i % 2 else "routine"
            ax.fill_between([p, q], -0.7, top, color=BAND[kind], linewidth=0, zorder=0)
            if min(q, b) - max(p, a) > 12:
                ax.text((max(p, a) + min(q, b)) / 2, top - 0.25, "escalation" if i % 2 else "routine rounds",
                        fontsize=6.5, color=MUTED, ha="center", va="center")

        # uplink strip
        for p, q in zip(edges, edges[1:]):
            rate = cfg.budget.rate_at(p + t_f + 1e-6)
            ax.barh(uplink_y, q - p, left=p, height=0.55, color="#b4b4b4" if rate >= 1000 else "#e2e2e2",
                    linewidth=0)
            if min(q, b) - max(p, a) > 6:
                ax.text((max(p, a) + min(q, b)) / 2, uplink_y, rate_text(rate), fontsize=6.5,
                        color=TEXT, ha="center", va="center")

        # the fault
        if a <= 0 <= b:
            ax.plot([0, 0], [-0.7, uplink_y + 0.6], color=RED, linewidth=0.9, zorder=4)
            ax.text(0, uplink_y + 0.6, " fault starts", color=RED, fontsize=7, va="center", ha="left")

        # rows
        for i, (start, _, kind, end, d) in enumerate(rows):
            y = n - 1 - i
            if kind == "alarm":
                ax.plot(start, y, marker="v", color=TEXT, markersize=5.5, linestyle="none", zorder=4)
            elif kind == "skipped":
                ax.barh(y, 1.2, left=start, height=BAR, facecolor="white", edgecolor=BLUE, linewidth=0.8, zorder=3)
            else:
                color = BLUE if kind == "round" else ORANGE
                ax.barh(y, max(end - start, 0.8), left=start, height=BAR, color=color, linewidth=0, zorder=3)
                if d is not None:
                    ax.plot([end, x(d)], [y, y], color=color, linewidth=0.8, zorder=2)
            if d is None:
                continue
            v = verdict(d, root)
            if a <= x(d) <= b and v not in seen:
                seen.append(v)
            if t_ok is not None and abs(x(d) - t_ok) < 1e-6:
                ax.plot(x(d), y, marker="*", markersize=10, color=TEAL, markeredgecolor=TEXT, markeredgewidth=0.4,
                        linestyle="none", zorder=5)
                if a <= x(d) <= b:
                    ax.text(x(d) + 2, y, f"first correct diagnosis, {t_ok:.0f} s after the fault", fontsize=6.5,
                            color=TEXT, va="center")
            else:
                ax.plot(x(d), y, zorder=5, **diagnosis_marker(v))

        # mark the cut between spans with a slash on each side
        if k:
            axes[k - 1].spines["right"].set_visible(False)
            for side, at in ((axes[k - 1], 1.0), (ax, 0.0)):
                w = 0.6 / (side.get_xlim()[1] - side.get_xlim()[0])  # the same slant on both sides
                side.plot([at - w, at + w], [-0.03, 0.03], transform=side.transAxes, color=MUTED, clip_on=False,
                          linewidth=0.8)

    axes[0].set_yticks([n - 1 - i for i in range(n)] + [uplink_y], [r[1] for r in rows] + ["Uplink"])
    fig.supxlabel("Seconds since the fault starts",
                  fontsize=8, y=-0.05)

    # caption: the uplink drop, how each escalation started, grew and ended, the first correct diagnosis
    if len(edges) == 3:
        before, after = cfg.budget.rate_at(drop.start_s - 1e-6), cfg.budget.rate_at(drop.start_s)
        caption.append(f"The uplink drops from {rate_text(before)} to {rate_text(after)} {t_f - drop.start_s:.0f} s "
                       "before.")
    for i, e in enumerate(enters):
        where = "the faulty service" if root in e.get("suspects", []) else "another service"
        if e["trigger"] == "round":
            d = max((d for d in by["diagnosis"] if d["trigger"] == "round" and d["t_ms"] <= e["t_ms"]),
                    key=lambda d: d["t_ms"])
            kind = "uncertain" if d.get("uncertain") else "anomalous"
            early = ", on data from before the fault," if d["newest_window_end_ms"] < fault["t_f_ms"] else ""
            notes.append((x(e), f"At {x(e):.0f} s the last round's verdict{early} is {kind} and starts an "
                                f"escalation on {where}."))
        else:
            notes.append((x(e), f"At {x(e):.0f} s an alarm notice starts an escalation on {where}."))
        for w in by["escalation_widen"]:
            if escalations[i][0] <= x(w) <= escalations[i][1]:
                target = "the faulty service" if w["service"] == root else "another service"
                why = "on its alarm notice" if w["reason"] == "alarm" else f"({w['reason']})"
                notes.append((x(w), f"At {x(w):.0f} s it widens to {target} {why}."))
        if i < len(exits):
            notes.append((escalations[i][1], f"The escalation ends at {escalations[i][1]:.0f} s "
                                             f"({exits[i]['reason']} exit)."))
    if t_ok is not None:
        notes.append((t_ok, f"First correct diagnosis at {t_ok:.0f} s (anomaly declared, faulty service ranked "
                            "first, and the next 2 diagnoses agree)."))

    # legend: what the bars and markers mean
    blank = Line2D([], [], linestyle="none")
    legend_rows = [
        [(blank, "Requests:"),
         (Patch(color=BLUE, linewidth=0), "routine round data arriving"),
         (Line2D([], [], color=BLUE, linewidth=0.8), "waiting for the round deadline"),
         (Patch(color=ORANGE, linewidth=0), "escalation data arriving"),
         (Patch(facecolor="white", edgecolor=BLUE, linewidth=0.8), "round skipped"),
         (Line2D([], [], marker="v", color=TEXT, linestyle="none", markersize=5), "alarm notice")],
        [(blank, "Diagnoses:")]
        + [(Line2D([], [], **diagnosis_marker(v)), VERDICT[v][0]) for v in VERDICT if v in seen]
        + ([(Line2D([], [], marker="*", color=TEAL, markeredgecolor=TEXT, markeredgewidth=0.4, linestyle="none",
                    markersize=8), "first correct")] if t_ok is not None else []),
    ]
    for k, row in enumerate(legend_rows):
        handles, texts = zip(*row)
        leg = fig.legend(handles, texts, loc="upper left", bbox_to_anchor=(0, -0.11 - 0.06 * k), ncol=len(row),
                         handlelength=1.2, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
        leg.legend_handles[0].set_visible(False)

    out = args.out or args.run / "incident.pdf"
    fig.savefig(out)
    caption += [n for _, n in sorted(notes)]
    out.with_suffix(".caption.txt").write_text(" ".join(caption) + "\n")
    print(f"saved {out}\n" + " ".join(caption))


if __name__ == "__main__":
    main()
