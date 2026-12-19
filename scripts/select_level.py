"""Choose the controller's level cap and the Exp 2 fixed levels on validation.

  python -m scripts.select_level [--rates 30000 1000 20]

Score of a (length, bits) level: mean validation joint score over the two conditions the
runtime produces (all modalities, fresh; all modalities, mixed-age reuse of older items), from
results/dofm_validation.json (scripts/train_dofm.py). Test is not used.
- level cap: the cheapest level (wire bytes per item) whose score is within MARGIN of the best.
- fixed level per capacity (the `fixedlevel_*` arms of Exp 2): the best-scoring level whose full TT round fits the round
  deadline at that rate (rate x deadline); if none fits, the cheapest level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from distributed_ofm.config import load_config
from distributed_ofm.edge.round_controller import LEVELS, REPLY_BASE
from distributed_ofm.protocol.messages import item_wire_size

MARGIN = 0.01  # joint score; fixed before any run
TABLE = Path("results/dofm_validation.json")
DATA_CHECKS = Path("results/data_checks.json")


def scores() -> dict[tuple[int, int], float]:
    rows = [r for r in json.loads(TABLE.read_text())["validation"]
            if r["modalities"] == "all" and r["age"] in ("fresh", "reuse")]
    out: dict[tuple[int, int], list[float]] = {}
    for r in rows:
        out.setdefault((r["length"], r["bits"]), []).append(r["joint"])
    return {level: sum(v) / len(v) for level, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/dofm.json"))
    parser.add_argument("--rates", type=float, nargs="+", default=[30000, 1000, 20])
    args = parser.parse_args()
    cfg = load_config(args.config)
    score = scores()
    best = max(score.values())
    cap = min((lv for lv in LEVELS if score[lv] >= best - MARGIN), key=lambda lv: (item_wire_size(*lv), lv))
    items = json.loads(DATA_CHECKS.read_text())["apps"]["TT"]["round_items"]
    fixed = {}
    for rate in args.rates:
        room = rate * cfg.round_deadline_s
        fits = [lv for lv in LEVELS if items * item_wire_size(*lv) + cfg.edge_nodes * REPLY_BASE <= room]
        fixed[rate] = max(fits, key=lambda lv: score[lv]) if fits else LEVELS[0]
    print(json.dumps({"best_score": round(best, 4), "margin": MARGIN, "level_cap": cap,
                      "cap_score": round(score[cap], 4), "fixed_level": {str(r): lv for r, lv in fixed.items()},
                      "round_deadline_s": cfg.round_deadline_s}, indent=2))


if __name__ == "__main__":
    main()
