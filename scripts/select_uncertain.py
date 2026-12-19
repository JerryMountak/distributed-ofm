"""Choose the "uncertain" threshold on validation.

  python -m scripts.select_uncertain --config configs/train_dofm.json

A routine-round verdict is uncertain when the model says healthy but
P(anomaly) >= threshold; such a round starts an escalation. Threshold: the
smallest value for which healthy validation windows give at most
FALSE_ESCALATIONS_PER_HOUR uncertain verdicts at one round per Tr (the local
detector's false-alarm cap). Condition: all modalities, fresh, length/bits
drawn as in training. Writes results/dofm_uncertain.json; test is not used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from distributed_ofm.runtime.models import load_model
from scripts.train_dofm import inputs, load, rows

FALSE_ESCALATIONS_PER_HOUR = 3.0
OUTPUT = Path("results/dofm_uncertain.json")


@torch.inference_mode()
def p_anomaly(model, data, idx, seed: int) -> tuple[np.ndarray, np.ndarray]:
    gen = torch.Generator().manual_seed(seed)
    p, pred = [], []
    for start in range(0, len(idx), 128):
        out = model.diagnose(*inputs(model, data, idx[start:start + 128], gen, modalities="all", age="fresh"))
        prob = torch.softmax(out["system_logits"], -1)
        p.append(1 - prob[:, model.normal_idx])
        pred.append(prob.argmax(-1) != model.normal_idx)
    return torch.cat(p).numpy(), torch.cat(pred).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    data = load(Path(cfg["cache"]), cfg["routine_interval_s"])
    model = load_model(Path(cfg["output"]))
    idx = rows(data, "validation")
    p, declared = p_anomaly(model, data, idx, cfg["seed"])
    healthy = data["y"][torch.as_tensor(idx)].numpy() == model.normal_idx
    cap = FALSE_ESCALATIONS_PER_HOUR * cfg["routine_interval_s"] / 3600
    quiet = p[healthy & ~declared]  # healthy windows the model also calls healthy
    candidates = np.sort(np.unique(np.append(quiet, 1.0)))
    threshold = next(t for t in candidates if (quiet >= t).sum() / healthy.sum() <= cap)
    missed = ~healthy & ~declared
    result = {
        "uncertain_threshold": float(threshold),
        "false_escalations_per_hour_cap": FALSE_ESCALATIONS_PER_HOUR,
        "routine_interval_s": cfg["routine_interval_s"],
        "model": cfg["output"],
        "validation_windows": int(len(idx)),
        "healthy_declared_anomalous": float(declared[healthy].mean()),
        "healthy_uncertain": float((quiet >= threshold).sum() / healthy.sum()),
        "faulty_missed": float(missed.sum() / (~healthy).sum()),
        "faulty_missed_but_uncertain": float((p[missed] >= threshold).sum() / (~healthy).sum()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
