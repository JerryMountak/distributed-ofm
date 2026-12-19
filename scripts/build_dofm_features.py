"""Build the DOFM feature cache: metric embeddings + edge log/trace deviation items.

  python -m scripts.build_dofm_features [--source S] [--output O]

Metric embeddings, labels, windows and splits come from the stride-15 trimodal
cache. Log and trace items are computed from the raw EADRO logs and spans with
`distributed_ofm.edge.features`, per service and window, in time order (causal
baselines). Callee statistics are attributed to the called service, as the
cloud does when it routes them.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.edge.data.loaders.eadro import EADROLoader
from distributed_ofm.edge.features import (
    CALLEE_STATS, LOG_STATS, TRACE_STATS, TemplateSeverity, callee_stats, deviation, drop_inactive, log_stats,
    trace_stats,
)
from distributed_ofm.edge.preprocessing.logs import BasicLogPreprocessor
from distributed_ofm.runtime.models import load_minilm

SOURCE = PROJECT_ROOT / "data/features/eadro_trimodal_seed42_ws60_s15.pt"
OUTPUT = PROJECT_ROOT / "data/features/eadro_dofm_ws60_s15.pt"
DATASET = PROJECT_ROOT / "data/datasets/eadro"


def episode_logs(stream, windows, severity, pp) -> np.ndarray:
    lines = sorted((ts, msg) for ts, msg in stream.entries if ts is not None)
    ts = np.array([t for t, _ in lines])
    raw = [m for _, m in lines]
    templates = [pp.template_message(m) for m in raw]
    out = np.zeros((len(windows), len(LOG_STATS)))
    for w, (lo, hi) in enumerate(windows):
        a, b = np.searchsorted(ts, lo), np.searchsorted(ts, hi)
        out[w] = log_stats(templates[a:b], raw[a:b], severity)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    started = time.time()
    cache = torch.load(args.source, map_location="cpu", weights_only=False)
    vocab, mask = cache["service_vocab"], cache["service_mask"].bool().numpy()
    names = cache["episode_names"]
    samples = {s.sample_id: s for s in
                EADROLoader(str(DATASET)).load(faults=True, load_logs=True, load_traces=True)}
    severity, pp = TemplateSeverity(load_minilm()), BasicLogPreprocessor()
    n, s_count = len(cache["sample_idx"]), len(vocab)
    log_items = np.zeros((n, s_count, 4 * len(LOG_STATS)), np.float32)
    trace_items = np.zeros((n, s_count, 4 * (len(TRACE_STATS) + len(CALLEE_STATS))), np.float32)
    for e, name in enumerate(names):
        rows = np.flatnonzero(cache["sample_idx"].numpy() == e)
        rows = rows[np.argsort(cache["window_bounds"][rows, 1].numpy())]
        windows = [tuple(map(float, cache["window_bounds"][r])) for r in rows]
        ends = np.array([w[1] for w in windows])
        sample = samples[name]
        traces = sample.signals.get("traces", [])
        own, called = trace_stats(traces, windows), callee_stats(traces, windows)
        logs = sample.signals.get("logs") or {}
        for service, s in vocab.items():
            if service in logs:
                x = episode_logs(logs[service], windows, severity, pp)
                log_items[rows, s] = deviation(ends, drop_inactive(ends, x, x[:, 0]))
            t = np.concatenate([own.get(service, np.full((len(rows), len(TRACE_STATS)), np.nan)),
                                called.get(service, np.full((len(rows), len(CALLEE_STATS)), np.nan))], 1)
            activity = np.nan_to_num(t[:, 0]) + np.nan_to_num(t[:, len(TRACE_STATS)])
            trace_items[rows, s] = deviation(ends, drop_inactive(ends, t, activity))
        print(f"episode {e + 1}/{len(names)} ({time.time() - started:.0f}s, MiniLM runs {severity.encoder_runs})",
              flush=True)
    log_items *= mask[..., None]
    trace_items *= mask[..., None]
    metric = cache["embeddings"][:, :, 0, :cache["input_dims"]["metric"]].float()
    out = {k: v for k, v in cache.items() if k not in ("embeddings", "input_dims")}
    out["embeddings"] = torch.cat([metric, torch.from_numpy(log_items), torch.from_numpy(trace_items)], -1).unsqueeze(2)
    out["input_dims"] = {"metric": metric.shape[-1], "log": log_items.shape[-1], "trace": trace_items.shape[-1]}
    out["dofm_features"] = {"source": str(args.source), "log_stats": LOG_STATS, "trace_stats": TRACE_STATS,
                            "callee_stats": CALLEE_STATS, "minilm_template_runs": severity.encoder_runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    print(f"saved {args.output} {out['input_dims']} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
