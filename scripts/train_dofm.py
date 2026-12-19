"""Train the edge projector and cloud fusion/head; write the validation table.

  python -m scripts.train_dofm --config configs/train_dofm.json

Training samples, per item: length and bits (uniform over the controller's
levels), availability (whole rows metrics-only, single log/trace items
dropped) and age (fresh, or the item from the window one Tr earlier).

Checkpoint selection (fixed before training): the epoch with the best mean
validation joint score, (macro-F1 + RCA MRR) / 2, over three conditions:
all modalities at full width, metrics-only at full width, and the training
sampling distribution with a fixed seed.

Validation table: every (length, bits) level x {all, metrics-only} x
{fresh, mixed-age reuse, mixed-age mask}, plus the original OFM
checkpoint at full input as the reference. The test split is not loaded.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from distributed_ofm.training.dofm_model import BITS, LENGTHS, MODALITIES, DofmModel, loss_fn, transmit


# --- data ---
def load(cache_path: Path, routine_interval_s: int) -> dict:
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    x = cache["embeddings"][:, :, 0].float()
    dims = cache["input_dims"]
    log = x[..., dims["metric"]:dims["metric"] + dims["log"]]
    trace = x[..., dims["metric"] + dims["log"]:]
    mask = cache["service_mask"].bool()
    has = torch.stack((mask, log.abs().sum(-1) > 0, trace.abs().sum(-1) > 0), -1) & mask.unsqueeze(-1)
    ends = cache["window_bounds"][:, 1].double()
    episode = cache["sample_idx"]
    previous = torch.full((len(x),), -1, dtype=torch.long)
    lookup = {(int(e), round(float(t))): i for i, (e, t) in enumerate(zip(episode, ends))}
    for i, (e, t) in enumerate(zip(episode, ends)):
        previous[i] = lookup.get((int(e), round(float(t)) - routine_interval_s), -1)
    return {"x": x, "has": has, "mask": mask, "previous": previous, "episode": episode,
            "y": cache["anomaly_type"].long(), "rc": cache["root_cause_service"].long(),
            "dims": dims, "split": cache["split_episodes"], "fault_types": cache["fault_types"]}


def rows(data: dict, split: str) -> np.ndarray:
    return np.flatnonzero(np.isin(data["episode"].numpy(), data["split"][split]))


# --- conditions ---
def inputs(model, data, idx, gen, *, modalities="sampled", level=None, age="sampled", cfg=None):
    """Received inputs for rows `idx`: (z, available, age_tr, service_mask)."""
    idx = torch.as_tensor(idx)
    z = model.encode_all(data["x"][idx])
    available = data["has"][idx].clone()
    shape = available.shape
    rand = lambda: torch.rand(shape, generator=gen)  # noqa: E731
    if age == "fresh":
        stale = torch.zeros(shape, dtype=torch.bool)
    else:
        stale = rand() < (cfg["stale_probability"] if age == "sampled" else 0.5)
    prev = data["previous"][idx]
    if bool(stale.any()):
        old = model.encode_all(data["x"][prev.clamp(min=0)])
        old_has = data["has"][prev.clamp(min=0)] & (prev >= 0)[:, None, None]
        z = torch.where(stale.unsqueeze(-1), old, z)
        available = torch.where(stale, old_has, available)
    age_tr = stale.float()
    if age == "mask":  # "mask": items older than the last round are not used
        available &= ~stale
    if modalities == "metrics":
        available[..., 1:] = False
    elif modalities == "sampled":
        metrics_only = torch.rand(shape[0], generator=gen) < cfg["metrics_only_probability"]
        available[metrics_only, :, 1:] = False
        available[..., 1:] &= rand()[..., 1:] >= cfg["item_drop_probability"]
    if level is None:
        length = torch.tensor(LENGTHS)[torch.randint(len(LENGTHS), shape, generator=gen)]
        bits = torch.tensor(BITS)[torch.randint(len(BITS), shape, generator=gen)]
    else:
        length, bits = torch.full(shape, level[0]), torch.full(shape, level[1])
    z = transmit(z, length, bits) * available.unsqueeze(-1)
    return z, available, age_tr, data["mask"][idx]


# --- scores ---
def score(system_logits, service_logits, y, rc, normal_idx=0) -> dict:
    n = system_logits.shape[1]
    pred = system_logits.argmax(-1)
    f1 = []
    for c in range(n):
        tp = int(((pred == c) & (y == c)).sum())
        fp, fn = int(((pred == c) & (y != c)).sum()), int(((pred != c) & (y == c)).sum())
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    healthy, faulty = y == normal_idx, y != normal_idx
    declared = pred != normal_idx
    has_rc = rc >= 0
    ranks = (service_logits[has_rc].argsort(-1, descending=True) == rc[has_rc, None]).float().argmax(-1)
    macro = float(np.mean(f1))
    mrr = float((1 / (ranks + 1)).mean()) if bool(has_rc.any()) else float("nan")
    return {"accuracy": float((pred == y).float().mean()), "macro_f1": macro,
            "healthy_declared_anomalous": float(declared[healthy].float().mean()),
            "faulty_missed": float((~declared[faulty]).float().mean()),
            "rca_mrr": mrr, "rca_at_1": float((ranks == 0).float().mean()) if bool(has_rc.any()) else float("nan"),
            "joint": (macro + mrr) / 2}


@torch.inference_mode()
def evaluate(model, data, idx, seed, batch_size=128, **condition) -> dict:
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    system, service = [], []
    for start in range(0, len(idx), batch_size):
        out = model.diagnose(*inputs(model, data, idx[start:start + batch_size], gen, **condition))
        system.append(out["system_logits"])
        service.append(out["service_logits"])
    t = torch.as_tensor(idx)
    return score(torch.cat(system), torch.cat(service), data["y"][t], data["rc"][t], model.normal_idx)


def selection_score(model, data, idx, cfg) -> float:
    full = (max(LENGTHS), 32)
    conditions = [dict(modalities="all", level=full, age="fresh"),
                  dict(modalities="metrics", level=full, age="fresh"),
                  dict(cfg=cfg)]
    return float(np.mean([evaluate(model, data, idx, cfg["seed"], **c)["joint"] for c in conditions]))


# --- training ---
def train(cfg: dict, data: dict) -> tuple[DofmModel, dict]:
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_idx, val_idx = rows(data, "train"), rows(data, "validation")
    model = DofmModel(data["dims"], len(data["fault_types"]), 0, dropout=cfg["dropout"])
    counts = torch.bincount(data["y"][torch.as_tensor(train_idx)], minlength=model.n_classes).float()
    criterion = loss_fn(model.n_classes, 0, counts.sum() / (len(counts) * counts.clamp(min=1)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    best, best_epoch, best_state, history = -1.0, 0, None, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=gen).numpy()]
        total = 0.0
        for start in range(0, len(order), cfg["batch_size"]):
            idx = order[start:start + cfg["batch_size"]]
            out = model.diagnose(*inputs(model, data, idx, gen, cfg=cfg))
            t = torch.as_tensor(idx)
            loss, _ = criterion(out, data["y"][t], data["rc"][t])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        selection = selection_score(model, data, val_idx, cfg)
        history.append({"epoch": epoch, "train_loss": total / len(train_idx), "selection": selection})
        print(f"epoch {epoch}: loss {total / len(train_idx):.4f} selection {selection:.4f}", flush=True)
        if selection > best:
            best, best_epoch, best_state = selection, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "selection_score": best, "history": history}


# --- reference: the original OFM checkpoint at full input ---
@torch.inference_mode()
def reference(cfg: dict) -> dict:
    from distributed_ofm.training.trimodal_prefix import TrimodalPrefixModel

    ckpt = torch.load(cfg["reference_checkpoint"], map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]
    model = TrimodalPrefixModel(ckpt["input_dims"], len(ckpt["fault_types"]), ckpt["prefix_dims"],
                                normal_idx=ckpt["normal_idx"], dropout=mc["dropout"],
                                truncated_prefix_weight=mc["truncated_prefix_weight"], lambda_cls=mc["lambda_cls"],
                                lambda_rca=mc["lambda_rca"], lambda_det=mc["lambda_det"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    data = load(Path(cfg["reference_cache"]), cfg["routine_interval_s"])
    if data["split"] != ckpt["split_episodes"]:
        raise ValueError("reference checkpoint split differs from the cache")
    idx = rows(data, "validation")
    cache = torch.load(cfg["reference_cache"], map_location="cpu", weights_only=False)
    system, service = [], []
    for start in range(0, len(idx), 128):
        t = torch.as_tensor(idx[start:start + 128])
        out = model(cache["embeddings"][t].float(), service_mask=data["mask"][t])[max(ckpt["prefix_dims"])]
        system.append(out["system_logits"])
        service.append(out["service_logits"])
    t = torch.as_tensor(idx)
    return {"checkpoint": cfg["reference_checkpoint"], "cache": cfg["reference_cache"],
            "note": "trained on the stride-60 cache with all-spans trace features; scored on stride-15 validation",
            **score(torch.cat(system), torch.cat(service), data["y"][t], data["rc"][t])}


def table(model, data, cfg) -> list[dict]:
    idx = rows(data, "validation")
    out = []
    for modalities in ("all", "metrics"):
        for age in ("fresh", "reuse", "mask"):
            for level in [(n, b) for n in LENGTHS for b in BITS]:
                result = evaluate(model, data, idx, cfg["seed"], modalities=modalities, level=level, age=age)
                out.append({"modalities": modalities, "age": age, "length": level[0], "bits": level[1], **result})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    started = time.time()
    data = load(Path(cfg["cache"]), cfg["routine_interval_s"])
    model, fit = train(cfg, data)
    result = {"config": cfg, "fit": fit, "reference": reference(cfg), "validation": table(model, data, cfg),
              "train_seconds": round(time.time() - started)}
    Path(cfg["output"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dims": data["dims"], "fault_types": data["fault_types"],
                "modalities": MODALITIES, "config": cfg, "fit": fit}, cfg["output"])
    Path(cfg["table"]).write_text(json.dumps(result, indent=2))
    print(f"saved {cfg['output']} and {cfg['table']}")


if __name__ == "__main__":
    main()
