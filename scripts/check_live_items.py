"""Check that items computed at the edge from raw telemetry equal the training cache.

  python -m scripts.check_live_items [--episode 11] [--metric-every 10]

Replays one episode through one `LiveItems` per node (service-to-node mapping
of configs/dofm.json), exchanging caller views between nodes as the runtime
does, and compares every log and trace item, and the metric item of every
`metric-every`-th window, with the cached features. Validation episode by default.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from distributed_ofm.config import load_config
from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.edge.features import TemplateSeverity
from distributed_ofm.edge.live_items import LiveItems, episode_data, step_all
from distributed_ofm.protocol import Modality
from distributed_ofm.runtime.main import CACHE, RAW_METRICS
from distributed_ofm.runtime.models import load_mantis, load_minilm

DATASET = PROJECT_ROOT / "data/datasets/eadro"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", type=int, default=11)
    parser.add_argument("--metric-every", type=int, default=10)
    args = parser.parse_args()
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    raw = torch.load(RAW_METRICS, map_location="cpu", weights_only=False)
    rows = (cache["sample_idx"] == args.episode).nonzero().flatten().numpy()
    rows = rows[np.argsort(cache["window_bounds"][rows, 1].numpy())]
    active = cache["service_mask"][rows].numpy().astype(bool)
    services = {name: i for name, i in cache["service_vocab"].items() if active[:, i].any()}
    nodes = load_config(PROJECT_ROOT / "configs/dofm.json").node_services(services)
    node_of = {s: n for n, ss in enumerate(nodes) for s in ss}
    started = time.time()
    data = episode_data(DATASET, cache["episode_names"][args.episode], cache["service_vocab"], nodes)
    embed, mantis = load_minilm(), load_mantis()
    edges = [LiveItems(n, node_of, ss, d, TemplateSeverity(embed), mantis) for n, (ss, d) in enumerate(zip(nodes, data))]
    dims = cache["input_dims"]
    offsets = {Modality.METRICS: (0, dims["metric"]), Modality.LOGS: (dims["metric"], dims["log"]),
               Modality.TRACES: (dims["metric"] + dims["log"], dims["trace"])}
    worst = {m: 0.0 for m in Modality}
    compared = {m: 0 for m in Modality}
    for k, row in enumerate(rows):
        start, end = map(float, cache["window_bounds"][row])
        key = round(1000 * end)
        step_all(edges, key, start, end)
        for n, edge in enumerate(edges):
            for s in edge.services:
                if not active[k, s]:
                    continue
                for m in Modality:
                    if m == Modality.METRICS and k % args.metric_every:
                        continue
                    lo, width = offsets[m]
                    want = cache["embeddings"][row, s, 0, lo:lo + width].numpy()
                    got = edge.vector(s, m, key, raw["x"][row, s].numpy().T)
                    worst[m] = max(worst[m], float(np.abs(got - want).max()))
                    compared[m] += 1
        if k % 50 == 0:
            print(f"window {k}/{len(rows)} ({time.time() - started:.0f}s) max diff so far "
                  f"{ {m.name: round(v, 6) for m, v in worst.items()} }", flush=True)
    runs = sum(e.severity.encoder_runs for e in edges)
    print(f"episode {args.episode}: compared { {m.name: c for m, c in compared.items()} }, "
          f"max abs diff { {m.name: worst[m] for m in Modality} }, MiniLM template runs {runs}, "
          f"{time.time() - started:.0f}s")
    ok = worst[Modality.LOGS] < 1e-5 and worst[Modality.TRACES] < 1e-5 and worst[Modality.METRICS] < 1e-4
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
