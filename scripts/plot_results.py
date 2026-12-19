"""Paper figures and tables from the experiment reports (Exp 2-5; Exp 1: scripts/plot_incident.py).

  python -m scripts.plot_results [--out results/figures]

Reads results/experiments/<experiment>_<split>.json (`run_experiment report`), the
validation table results/dofm_validation.json and, for Exp 4, the cloud logs of its runs.
Figures show the test split; every table has test and validation (the split the settings
were chosen on). Writes:
  exp2_levels.pdf     validation score vs bytes of one full round, 24 (length, bits) levels
  exp2_capacity.pdf   median delay and success rate vs uplink capacity, 3 arms
  exp3_alarms.pdf     the same vs Tr, alarms on / ignored; cpu_load and network faults
  tables/exp{1,2,3,4}.tex  LaTeX tabulars (\\hline only, no extra packages)
  tables.md           the same tables, plus the Exp 4 paired and mechanism counts
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

from distributed_ofm.edge.round_controller import LEVELS, REPLY_BASE
from distributed_ofm.protocol.messages import item_wire_size
from scripts.paper_style import COLUMN_IN, MUTED, SERIES, TEXT, use

RESULTS = Path("results/experiments")
SPLITS = ("test", "validation")
CPU = {"cpu_load"}  # the only fault type visible in raw metrics (scripts/data_checks.py)
NETWORK = {"network_delay", "network_loss"}
CAPACITIES = (("limited", "20 B/s"), ("moderate", "1 kB/s"), ("ample", "30 kB/s"))
EXP1_ARMS = (("Framework", "full"), ("Fixed level", "fixedlevel"), ("Full precision", "fixedfull"))
TRS = (60, 120, 240)
EXP2_ARMS = (("Alarms on", ("full_ample", "full_tr120", "full_tr240")),
             ("Alarms ignored", ("noalarm_tr60", "noalarm_tr120", "noalarm_tr240")))
TIE_S = 1.0  # Exp 4 paired count: delays within this are "equal"


def load(exp: str, split: str) -> dict:
    return json.loads((RESULTS / f"{exp}_{split}.json").read_text())


# ---- numbers -------------------------------------------------------------------------
def faults(arm: dict, types: set[str] | None = None) -> list[dict]:
    return [f for r in arm["runs"] for f in r["faults"] if types is None or f["type"] in types]


def stats(arm: dict, types: set[str] | None = None) -> dict:
    """Correct count, fault count, median and quartiles of the successful delays."""
    fs = faults(arm, types)
    d = sorted(f["delay_s"] for f in fs if f["delay_s"] is not None)
    out = {"ok": len(d), "n": len(fs), "median": None, "q1": None, "q3": None}
    if d:
        q1, _, q3 = statistics.quantiles(d, n=4, method="inclusive") if len(d) > 1 else (d[0], d[0], d[0])
        out.update(median=statistics.median(d), q1=q1, q3=q3)
    return out


def uplink_kb(arm: dict) -> float:
    """Uplink bytes per run (routine + escalation + alarm; caller views stay in the edge site)."""
    return sum(v for k, v in arm["bytes"].items() if k != "edge_link") / arm["runs_done"] / 1000


def log_trace_runs(arm: dict, purpose: str = "") -> float:
    """Log and trace encoder runs per run, of one purpose ('routine', 'escalation') or all."""
    runs = arm["encoder_runs"]
    return sum(v for k, v in runs.items() if k.startswith(purpose) and k.split("/")[1] in ("logs", "traces")) \
        / arm["runs_done"]


def edge_s(arm: dict) -> float:
    """Edge processing time per run, summed over nodes, in seconds."""
    return sum(arm["edge_ms"].values()) / arm["runs_done"] / 1000


def cell(s: dict, iqr: bool = False) -> str:
    """'27/32, 24.5 s' or '0/32, -'; with iqr, '27/32, 24.5 s (17.8-72.9)'."""
    if s["median"] is None:
        return f"{s['ok']}/{s['n']}, -"
    return f"{s['ok']}/{s['n']}, {s['median']:.1f} s" + (f" ({s['q1']:.1f}-{s['q3']:.1f})" if iqr else "")


# ---- figures -------------------------------------------------------------------------
def delay_and_success(ax_d, ax_s, labels: list[str], series: list[tuple[str, list[dict]]]) -> None:
    """Median delay (top) and success rate (bottom), one line per series; the spread is in the tables."""
    dodge = 0.12
    for k, (name, points) in enumerate(series):
        st = SERIES[k]
        xs = [i + (k - (len(series) - 1) / 2) * dodge for i in range(len(points))]
        good = [(x, p) for x, p in zip(xs, points) if p["median"] is not None]
        ax_d.plot([x for x, _ in good], [p["median"] for _, p in good], color=st["color"],
                  marker=st["marker"], linestyle=st["linestyle"], markeredgecolor="white",
                  markeredgewidth=0.6, label=name)
        for x, p in zip(xs, points):
            if p["median"] is None:  # nothing correct: mark it at the floor
                ax_d.plot([x], [0], marker="x", color=st["color"], markersize=5, clip_on=False, linestyle="none")
        ax_s.plot(xs, [100 * p["ok"] / p["n"] for p in points], color=st["color"], marker=st["marker"],
                  linestyle=st["linestyle"], markeredgecolor="white", markeredgewidth=0.6)
    ax_d.set_ylim(bottom=0)
    ax_s.set_ylim(-5, 105)
    ax_s.set_yticks([0, 50, 100])
    ax_s.set_xticks(range(len(labels)), labels)


def fig_levels(out: Path) -> None:
    rows = json.loads(Path("results/dofm_validation.json").read_text())["validation"]
    items = json.loads(Path("results/data_checks.json").read_text())["apps"]["TT"]["round_items"]
    nodes = 3
    assert len(LEVELS) == 24
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.9))
    best = max(r["joint"] for r in rows if r["modalities"] == "all" and r["age"] == "fresh")
    ax.axhspan(best - 0.01, best, color="#e6e6e6", linewidth=0, zorder=0, label="Within 0.01 of the best")
    for k, (age, name) in enumerate((("fresh", "All items fresh"), ("reuse", "Half one round old"))):
        pts = sorted((items * item_wire_size(r["length"], r["bits"]) + nodes * REPLY_BASE, r["joint"],
                      (r["length"], r["bits"])) for r in rows if r["modalities"] == "all" and r["age"] == age)
        st = SERIES[k]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle="none", marker=st["marker"],
                color=st["color"], markerfacecolor=st["color"] if k == 0 else "white", label=name)
        if age == "fresh":
            for b, s, lv in pts:
                if lv in ((8, 2), (256, 32)):
                    ax.annotate(f"({lv[0]}, {lv[1]})", (b, s), xytext=(0, 5), textcoords="offset points",
                                ha="center", fontsize=6.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_ylim(0.80, 0.90)
    ax.set_xlim(7e2, 1.3e5)
    ax.set_xlabel("Bytes of one full routine round (log scale)")
    ax.set_ylabel("Validation joint score")
    ax.legend(loc="lower right", handletextpad=0.3)
    fig.savefig(out / "exp2_levels.pdf")
    plt.close(fig)


def fig_exp2(out: Path) -> None:
    r = load("exp2_capacity", "test")
    fig, (ax_d, ax_s) = plt.subplots(2, 1, figsize=(COLUMN_IN, 2.6), sharex=True,
                                     gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    series = [(name, [stats(r[f"{prefix}_{cap}"]) for cap, _ in CAPACITIES]) for name, prefix in EXP1_ARMS]
    delay_and_success(ax_d, ax_s, [f"{rate}\n({cap})" for cap, rate in CAPACITIES], series)
    ax_d.set_ylabel("Delay to correct\ndiagnosis (s)")
    ax_s.set_ylabel("Correct (%)")
    ax_s.set_xlabel("Shared uplink capacity")
    ax_d.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=2.2, columnspacing=1.0)
    ax_d.annotate("none correct", (0.12, 0), xytext=(6, 4), textcoords="offset points", fontsize=6.5, color=MUTED)
    fig.savefig(out / "exp2_capacity.pdf")
    plt.close(fig)


def fig_exp3(out: Path) -> None:
    r = load("exp3_alarms", "test")
    fig, axes = plt.subplots(2, 2, figsize=(COLUMN_IN, 2.6), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12, "wspace": 0.08})
    for col, (types, title) in enumerate(((CPU, "CPU load (metric-visible)"), (NETWORK, "Network delay / loss"))):
        series = [(name, [stats(r[a], types) for a in arms]) for name, arms in EXP2_ARMS]
        delay_and_success(axes[0, col], axes[1, col], [f"{t}" for t in TRS], series)
        axes[0, col].set_title(title, loc="left")
        axes[1, col].set_xlabel("Routine interval $T_r$ (s)")
    axes[0, 0].set_ylabel("Delay to correct\ndiagnosis (s)")
    axes[1, 0].set_ylabel("Correct (%)")
    axes[0, 0].legend(loc="upper left", handlelength=2.2)
    fig.savefig(out / "exp3_alarms.pdf")
    plt.close(fig)


# ---- Exp 4 extras from the cloud logs ---------------------------------------------------
def run_key(run: dict) -> tuple:
    return run["episode"], run["case"]["injection"], run["case"]["offset_step"]


def paired(guided: dict, fixed: dict) -> dict:
    """Per case and offset: is the guided arm's delay lower, equal (within TIE_S) or higher?"""
    other = {run_key(r): r["faults"][0]["delay_s"] for r in fixed["runs"]}
    out = {"faster": 0, "equal": 0, "slower": 0, "only guided": 0, "only fixed": 0, "neither": 0}
    for r in guided["runs"]:
        a, b = r["faults"][0]["delay_s"], other[run_key(r)]
        if a is None or b is None:
            out["neither" if a is None and b is None else "only guided" if b is None else "only fixed"] += 1
        else:
            out["equal" if abs(a - b) <= TIE_S else "faster" if a < b else "slower"] += 1
    return out


def entry_on_root(arm: dict) -> dict:
    """Escalations started during the fault: did the first request include the faulty service,
    and if not, did a later request reach it before the exit?"""
    out = {"escalations": 0, "root in first request": 0, "reached by widening": 0}
    for run in arm["runs"]:
        fault = run["faults"][0]
        events = [json.loads(line) for line in (Path(run["run"]) / "logs/cloud.jsonl").read_text().splitlines()]
        open_ = None
        for e in events:
            if e["event"] == "escalation_enter" and fault["t_f_ms"] <= e["t_ms"] < fault["end_ms"]:
                open_ = {"first": None, "reached": False}
                out["escalations"] += 1
            elif e["event"] == "escalation_request" and open_ is not None:
                if open_["first"] is None:
                    open_["first"] = e["request"]
                hit = fault["service"] in e["services"]
                if e["request"] == open_["first"] and hit:
                    open_["first_hit"] = True
                elif hit:
                    open_["reached"] = True
            elif e["event"] == "escalation_exit" and open_ is not None:
                out["root in first request"] += bool(open_.get("first_hit"))
                out["reached by widening"] += bool(open_["reached"] and not open_.get("first_hit"))
                open_ = None
        if open_ is not None:  # still open at the run end
            out["root in first request"] += bool(open_.get("first_hit"))
            out["reached by widening"] += bool(open_["reached"] and not open_.get("first_hit"))
    return out


# ---- tables ---------------------------------------------------------------------------
def latex(header: list[str], rows: list[list[str]], align: str) -> str:
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_")  # noqa: E731
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\hline", " & ".join(map(esc, header)) + r" \\", r"\hline"]
    for row in rows:
        lines.append(r"\hline" if row is None else " & ".join(map(esc, row)) + r" \\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}", ""])


def markdown(title: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows if row is not None]
    return "\n".join(lines + [""])


def table_exp2() -> tuple[list, list]:
    t, v = load("exp2_capacity", "test"), load("exp2_capacity", "validation")
    rows = []
    for cap, rate in reversed(CAPACITIES):
        for name, prefix in EXP1_ARMS:
            a = f"{prefix}_{cap}"
            s = stats(t[a])
            iqr = f"{s['q1']:.1f}-{s['q3']:.1f} s" if s["median"] is not None else "-"
            rows.append([rate, name, cell(s), iqr, cell(stats(v[a])), f"{uplink_kb(t[a]):.1f}"])
        rows.append(None)
    header = ["Capacity", "Variant", "Correct, median delay (test)", "Delay IQR (test)", "(validation)",
              "Uplink kB/run (test)"]
    return header, rows[:-1]


def table_exp3() -> tuple[list, list]:
    t, v = load("exp3_alarms", "test"), load("exp3_alarms", "validation")
    rows = []
    for i, tr in enumerate(TRS):
        for name, arms in EXP2_ARMS:
            a = arms[i]
            rows.append([f"{tr} s", name, cell(stats(t[a], CPU), iqr=True), cell(stats(t[a], NETWORK), iqr=True),
                         cell(stats(v[a], CPU)), cell(stats(v[a], NETWORK))])
        rows.append(None)
    header = ["Tr", "Variant", "CPU (test), IQR", "Network (test), IQR", "CPU (validation)", "Network (validation)"]
    return header, rows[:-1]


def table_exp4() -> tuple[list, list]:
    rows = []
    for split in SPLITS:
        r = load("exp4_selection", split)
        for name, a in (("Cloud-guided", "full_ample"), ("Fixed at entry", "fixed_suspects")):
            arm = r[a]
            esc_b = arm["bytes"].get("escalation", 0) / arm["runs_done"]
            rows.append([split, name, cell(stats(arm)), f"{esc_b:.0f} ({1000 * uplink_kb(arm):.0f})",
                         f"{log_trace_runs(arm, 'escalation'):.1f} ({log_trace_runs(arm):.1f})"])
        rows.append(None)
    header = ["Split", "Suspects", "Correct, median delay", "Escalation bytes/run (total)",
              "Log+trace encoder runs/run, escalation (total)"]
    return header, rows[:-1]


def table_exp5() -> tuple[list, list]:
    rows = []
    live = load("exp5_overall", "test")
    for split in SPLITS:
        r = load("exp5_overall", split)
        for cap, rate in (("ample", "30 kB/s"), ("limited", "20 B/s")):
            for name, a in (("Framework", f"full_{cap}"), ("Routine only, full precision", f"periodic_{cap}_tr15")):
                arm = r[a]
                edge = f"{edge_s(live[a + '_live']):.1f}" if split == "test" else "-"
                rows.append([split, rate, name, str(arm["runs_done"]), cell(stats(arm)),
                             f"{uplink_kb(arm):.1f}", edge])
        rows.append(None)
    header = ["Split", "Capacity", "Variant", "Runs", "Correct, median delay", "Uplink kB/run",
              "Edge time s/run (live)"]
    return header, rows[:-1]


def tables(out: Path) -> None:
    (out / "tables").mkdir(exist_ok=True)
    md = ["# Paper tables (generated by scripts/plot_results.py)", "",
          "Cells: correct diagnoses / faults, median delay of the correct ones. Uplink bytes per run "
          "include routine, escalation and alarm traffic. Edge time: summed over the 3 nodes, from "
          "the live-item runs (test, offset 0).", ""]
    for name, (header, rows), align in (("exp2", table_exp2(), "llcccr"), ("exp3", table_exp3(), "llcccc"),
                                        ("exp4", table_exp4(), "llccc"), ("exp5", table_exp5(), "lllrcrr")):
        (out / "tables" / f"{name}.tex").write_text(latex(header, rows, align))
        md.append(markdown(name, header, rows))
    for split in SPLITS:
        r = load("exp4_selection", split)
        md.append(f"## exp4 paired, {split} (cloud-guided vs fixed, tie within {TIE_S:.0f} s)\n\n"
                  f"{paired(r['full_ample'], r['fixed_suspects'])}\n")
        for a in ("full_ample", "fixed_suspects"):
            md.append(f"## exp4 escalations during the fault, {split}, {a}\n\n{entry_on_root(r[a])}\n")
    (out / "tables.md").write_text("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    use()
    fig_levels(args.out)
    fig_exp2(args.out)
    fig_exp3(args.out)
    tables(args.out)
    print(f"written to {args.out}: exp2_levels.pdf exp2_capacity.pdf exp3_alarms.pdf tables/ tables.md")


if __name__ == "__main__":
    main()
