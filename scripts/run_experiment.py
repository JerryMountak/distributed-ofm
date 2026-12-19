"""Run, check and report the experiments of configs/experiments.json.

  python -m scripts.run_experiment run exp2_capacity --split validation [--parallel 8]
  python -m scripts.run_experiment status [exp2_capacity ...]
  python -m scripts.run_experiment report exp2_capacity --split validation

`run` runs every arm of the experiment on every clean case of the split (4 fault offsets per
Tr), one pool for all arms, case by case, so paired results arrive together. Resumable: a run
with a summary.json is kept, anything else is rerun; stop with Ctrl-C and rerun the same
command. Live arms (edge-time measurements) run afterwards, one at a time. An arm's "_run"
may limit splits, offsets and cases ([[episode, injection], ...]). Arms shared by
experiments run once: runs/arms/<arm>/<split>/e<E>_i<I>_o<K>. Test runs are refused until
experiments.json says frozen = true.
`report` writes results/experiments/<exp>_<split>.json (analyze_runs per arm) and prints a table.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from distributed_ofm.config import load_config
from distributed_ofm.data.eadro import PROJECT_ROOT
from scripts.analyze_runs import analyze_run, summarize
from scripts.run_cases import clean_cases, pending, run_jobs

EXPERIMENTS = PROJECT_ROOT / "configs/experiments.json"
ARMS = PROJECT_ROOT / "runs/arms"
SPLITS = ("validation", "test")


def load_plan() -> dict:
    plan = json.loads(EXPERIMENTS.read_text())
    values = {f"${k}": v for k, v in plan["settings"].items()}

    def resolve(x):
        if isinstance(x, dict):
            return {resolve(k): resolve(v) for k, v in x.items()}
        if isinstance(x, list):
            return [resolve(v) for v in x]
        if isinstance(x, str):
            for key, value in values.items():
                if key in x:
                    if value is None:
                        raise LookupError(f"{key[1:]} is not set in {EXPERIMENTS.name} (settings)")
                    if x == key:
                        return value
                    x = x.replace(key, str(value))
        return x

    plan["resolve"] = resolve
    arms = {}
    for key, over in plan["arms"].items():  # arm names may hold a setting; skip those not yet chosen
        try:
            name = resolve(key)
        except LookupError:
            continue
        if name in arms and resolve(arms[name]) != resolve(over):
            sys.exit(f"two different arms are both named {name} in {EXPERIMENTS.name}")
        arms[name] = over
    plan["arms"] = arms
    return plan


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out.get(k) or {}, v) if isinstance(v, dict) else v
    return out


def settings(cfg):
    """The config without its comments (keys starting with "_"): what a run depends on."""
    if isinstance(cfg, dict):
        return {k: settings(v) for k, v in cfg.items() if not k.startswith("_")}
    return [settings(v) for v in cfg] if isinstance(cfg, list) else cfg


def arm_config(plan: dict, arm: str) -> tuple[Path, dict]:
    """Write runs/arms/<arm>/config.json; return it and the arm's run options."""
    over = plan["resolve"](plan["arms"][arm])
    options = over.pop("_run", {})
    cfg = merge(json.loads((PROJECT_ROOT / plan["base"]).read_text()), over)
    path = ARMS / arm / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or settings(json.loads(path.read_text())) != settings(cfg):
        if any((ARMS / arm).glob("*/*/summary.json")):
            sys.exit(f"{arm}: its config changed after runs were made; move runs/arms/{arm} away first")
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    load_config(path)  # validate
    return path, options


def arm_jobs(plan: dict, arm: str, split: str, cache: dict, root: Path = ARMS,
             first: int | None = None) -> tuple[list, dict]:
    path, options = arm_config(plan, arm)
    if split not in options.get("splits", SPLITS):
        return [], options
    offsets = [0] if first else options.get("offsets")
    chosen = options.get("cases")  # [[episode, injection], ...]; default: every clean case
    cases = [c for c in clean_cases(cache, split, load_config(path))
             if (offsets is None or c[2] in offsets) and (chosen is None or [c[0], c[1]] in chosen)][:first]
    return [(path, root / arm / split / f"e{e}_i{i}_o{k}", e, i, k) for e, i, k in cases], options


def experiment_arms(plan: dict, name: str) -> list[str]:
    arms, unset = [], []
    for raw in plan["experiments"][name]["arms"]:
        try:
            arms.append(plan["resolve"](raw))
        except LookupError:
            unset.append(raw)
    if unset:
        print(f"{name}: not yet runnable (settings not chosen): {', '.join(unset)}", file=sys.stderr)
    return arms


def load_cache() -> dict:
    import torch

    from distributed_ofm.runtime.main import CACHE
    return torch.load(CACHE, map_location="cpu", weights_only=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "status", "report"))
    parser.add_argument("experiments", nargs="*")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--edge-host", default="toshinori")
    parser.add_argument("--dry-run", type=int, metavar="N",
                        help="run/report only the first N cases (offset 0) per arm, under runs/dryrun")
    args = parser.parse_args()
    root = PROJECT_ROOT / "runs/dryrun" if args.dry_run else ARMS
    plan = load_plan()
    names = args.experiments or list(plan["experiments"])
    unknown = set(names) - set(plan["experiments"])
    if unknown:
        sys.exit(f"unknown experiments {sorted(unknown)}; known: {list(plan['experiments'])}")
    cache = load_cache()

    if args.command == "status":
        for name in names:
            for split in plan["experiments"][name].get("splits", SPLITS):
                for arm in experiment_arms(plan, name):
                    jobs, _ = arm_jobs(plan, arm, split, cache)
                    if jobs:
                        print(f"{name:9s} {split:10s} {arm:34s} {len(jobs) - len(pending(jobs)):4d}/{len(jobs)}")
        return

    if len(names) != 1 or args.split is None:
        sys.exit(f"{args.command} needs one experiment and --split")
    name, split = names[0], args.split
    if split not in plan["experiments"][name].get("splits", SPLITS):
        sys.exit(f"{name} runs on {plan['experiments'][name]['splits']} only")
    arms = experiment_arms(plan, name)
    per_arm = {arm: arm_jobs(plan, arm, split, cache, root, args.dry_run) for arm in arms}

    if args.command == "run":
        if split == "test" and not plan["frozen"] and not args.dry_run:
            sys.exit("test runs need the frozen config: set \"frozen\": true in configs/experiments.json")
        order = {arm: k for k, arm in enumerate(arms)}
        cached = [(j, order[arm]) for arm, (jobs, options) in per_arm.items() if not options.get("live") for j in jobs]
        by_case = [j for j, _ in sorted(cached, key=lambda x: (x[0][2:], x[1]))]  # case by case, every arm
        live = [j for jobs, options in per_arm.values() if options.get("live") for j in jobs]
        failed = run_jobs(by_case, args.parallel, edge_host=args.edge_host)
        if live:
            failed += run_jobs(live, 1, edge_host=args.edge_host)
        if failed:
            sys.exit(f"{failed} runs failed; rerun the same command to retry them")
        return

    out, rows = {}, []
    for arm, (jobs, _) in per_arm.items():
        runs = [analyze_run(j[1], 600.0) for j in jobs if (j[1] / "summary.json").exists()]
        if not runs:
            continue
        group = summarize(runs)[0]
        out[arm] = {"runs_done": len(runs), "runs_planned": len(jobs), **group, "runs": runs}
        rows.append((arm, len(runs), len(jobs), group))
    path = PROJECT_ROOT / f"results/experiments/{name}_{split}{'_dryrun' if args.dry_run else ''}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print("bytes per run: sent by the edges / delivered to the cloud before the run ended")
    print(f"{'arm':34s} {'runs':>9s} {'success':>8s} {'median s':>9s} {'routine B sent/deliv.':>23s} "
          f"{'escal. B sent/deliv.':>21s}")
    for arm, done, planned, g in rows:
        median = "-" if g["median_delay_s"] is None else f"{g['median_delay_s']:.1f}"
        per_run = lambda kind, p: round(g[kind].get(p, 0) / done)  # noqa: E731
        print(f"{arm:34s} {done:4d}/{planned:<4d} {g['success_rate']:8.2f} {median:>9s} "
              f"{per_run('bytes', 'routine'):>11d}/{per_run('bytes_delivered', 'routine'):<11d} "
              f"{per_run('bytes', 'escalation'):>10d}/{per_run('bytes_delivered', 'escalation'):<10d}")
    print(f"written {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
