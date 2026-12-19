"""Process entry points: prepare a run directory, then start the relay, cloud and edge processes.

  python -m distributed_ofm.runtime.main prepare --cache C --episode E --config F --run-dir D
  python -m distributed_ofm.runtime.main relay|cloud|edge --run-dir D --t0 T [--node N] ...

`prepare` writes the run description (run.json), each edge node's windows
(edge<N>.pkl), with `live_items` each node's raw logs and spans (live<N>.pkl),
the detector, the trained model and the uncertain threshold into the run
directory; every process
then reads only the run directory. Logs go to <run-dir>/logs/<process>.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pickle
import shutil
from dataclasses import replace
from pathlib import Path

import joblib

from distributed_ofm.cloud.escalation.graph import dependency_graph
from distributed_ofm.cloud.escalation.manager import Escalation
from distributed_ofm.cloud.evidence_store import EvidenceStore
from distributed_ofm.config import load_config
from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.edge.detector import MetricDetector
from distributed_ofm.edge.features import TemplateSeverity
from distributed_ofm.edge.live_items import LiveItems, episode_data, step_all
from distributed_ofm.edge.telemetry import CACHE_MODALITIES, StubEncoder, WindowBuffer, episode_windows
from distributed_ofm.protocol.messages import wire_size
from distributed_ofm.runtime.cloud_node import CloudNode
from distributed_ofm.runtime.common import Clock, EventLog
from distributed_ofm.runtime.edge_node import EdgeNode
from distributed_ofm.runtime.models import (
    TrainedDiagnosis, TrainedEncoder, load_mantis, load_minilm, load_model, load_threshold,
)
from distributed_ofm.runtime.relay import Relay, run_relay
from distributed_ofm.runtime.seed import seed_replies

STUB_DIM = 256
RAW_METRICS = PROJECT_ROOT / "data/features/eadro_detector_ws60_s15.pt"
DETECTOR = PROJECT_ROOT / "results/edge_detector_s15.joblib"
CACHE = PROJECT_ROOT / "data/features/eadro_dofm_ws60_s15.pt"
DATASET = PROJECT_ROOT / "data/datasets/eadro"
MODEL = PROJECT_ROOT / "results/dofm_model.pt"
UNCERTAIN = PROJECT_ROOT / "results/dofm_uncertain.json"


OFFSET_STEPS = 4  # fault offsets per Tr, so results do not depend on where t_f falls between rounds


def case_segment(cache: dict, episode: int, injection: int, cfg, offset_step: int = 0, after_s: float = 300.0) -> dict:
    """One fault case per run: the time segment around one fault injection.

    The run starts at the first window start after the episode's previous fault ended (its
    clean lead-in) and ends `after_s` after t_f. Rounds run at phase + k * Tr; the phase puts
    t_f `offset_s` after a round: offset_s = phi0 + spacing * offset_step, where phi0 < stride
    places t_f on the window grid and spacing spreads OFFSET_STEPS offsets over Tr (a whole
    number of strides, at least one; Tr = 60 s: 15 s; 120 s: 30 s; 15 s: one offset only). The previous fault counts as already diagnosed, as in
    a system that ran through it.
    """
    import numpy as np

    bounds = cache["window_bounds"][cache["sample_idx"] == episode].numpy()
    t0 = float(bounds[:, 0].min())
    starts = np.unique(bounds[:, 0]) - t0
    stride = float(np.min(np.diff(starts)))
    faults = sorted(cache["injections"][episode], key=lambda f: f["start"])
    fault, previous = faults[injection], (faults[injection - 1] if injection else None)
    start = float(starts[starts >= (previous["end"] - t0 if previous else 0.0)][0])
    t_f = fault["start"] - t0 - start
    if t_f < cfg.window_s:
        raise ValueError(f"injection {injection} of episode {episode}: lead-in {t_f:.0f} s is shorter than W")
    spacing = stride * max(1, cfg.routine_interval_s // (OFFSET_STEPS * stride))
    offset = t_f % stride + spacing * offset_step
    if offset >= cfg.routine_interval_s:
        raise ValueError(f"offset {offset:.1f} s is not within Tr = {cfg.routine_interval_s} s")
    classes = cache["fault_types"]
    diagnosed = {} if previous is None else {
        previous["root_service"]: classes.index("cpu_load" if previous["type"] == "cpu_load" else "network")}
    return {"injection": injection, "offset_step": offset_step, "offset_s": round(offset, 3),
            "start_s": start, "duration_s": round(t_f + after_s, 3),
            "round_phase_ms": round(1000 * ((t_f - offset) % cfg.routine_interval_s)), "diagnosed": diagnosed}


def prepare(cache_path: Path, episode: int, config_path: Path, run_dir: Path,
            raw_path: Path | None = RAW_METRICS, detector_path: Path | None = DETECTOR,
            model_path: Path | None = MODEL, uncertain_path: Path | None = UNCERTAIN,
            case: tuple[int, int, float] | None = None) -> dict:
    """Without raw metrics or a detector, edges run routine rounds only (no local check).
    Without a model, the stub encoder and an empty diagnosis are used.
    `case` = (injection, offset step, seconds after t_f): one fault case (`case_segment`);
    otherwise the whole episode."""
    import torch

    cfg = load_config(config_path)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    raw = torch.load(raw_path, map_location="cpu", weights_only=False) if raw_path else None
    rows = cache["sample_idx"] == episode
    active = cache["service_mask"][rows].any(0)
    services = {name: i for name, i in cache["service_vocab"].items() if bool(active[i])}
    nodes = cfg.node_services(services)
    segment = case_segment(cache, episode, case[0], cfg, case[1], case[2]) if case else None
    begin = segment["start_s"] if segment else 0.0  # run time 0, s after the episode's first window start
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, run_dir / "config.json")
    windows, earlier, shifted = [], [], []
    for n, node_services in enumerate(nodes):
        all_windows = episode_windows(cache, episode, node_services, raw)
        offset_ms = round(1000 * begin)
        shifted.append([replace(w, end_ms=w.end_ms - offset_ms) for w in all_windows])
        node_windows = [replace(w, end_ms=w.end_ms - offset_ms) for w in all_windows
                        if w.end_ms - 1000 * cfg.window_s >= offset_ms]  # windows starting at or after run time 0
        earlier = [w for w in all_windows if w.end_ms - 1000 * cfg.window_s < offset_ms]
        windows.append(node_windows)
        with (run_dir / f"edge{n}.pkl").open("wb") as f:
            pickle.dump(node_windows, f)
    if cfg.live_items:
        data = episode_data(DATASET, cache["episode_names"][episode], cache["service_vocab"], nodes)
        if earlier:  # the statistics history and template cache a node running since the episode start has
            warm = [LiveItems(n, {s: n for n, ss in enumerate(nodes) for s in ss}, ss, d,
                              TemplateSeverity(load_minilm()), None) for n, (ss, d) in enumerate(zip(nodes, data))]
            for w in earlier:
                step_all(warm, w.end_ms - round(1000 * begin), *w.bounds)
            for d, items in zip(data, warm):
                d["warm"] = {"history": items.history, "templates": items.severity.cache}
        for n, d in enumerate(data):
            with (run_dir / f"live{n}.pkl").open("wb") as f:
                pickle.dump(d, f)
    if detector_path:
        shutil.copy(detector_path, run_dir / "detector.joblib")
    if model_path:
        model = load_model(model_path)
        if model.input_dims != {name: cache["input_dims"][name] for name, _ in CACHE_MODALITIES}:
            raise ValueError(f"{model_path} was trained on other input dims than {cache_path}")
        shutil.copy(model_path, run_dir / "model.pt")
        shutil.copy(uncertain_path, run_dir / "uncertain.json")
    seed = None
    if segment:  # the round before t_f, if the run cannot hold it (runtime.seed)
        issue_ms = round(1000 * (segment["duration_s"] - case[2] - segment["offset_s"]))
        if issue_ms < 1000 * cfg.window_s:
            dims = {m: cache["input_dims"][key] for key, m in CACHE_MODALITIES}
            encoder = TrainedEncoder(load_model(model_path, threads=1)) if model_path else StubEncoder(
                dims, STUB_DIM, cfg.seeds[0])
            replies = seed_replies(cfg, shifted, issue_ms, encoder)
            with (run_dir / "seed.pkl").open("wb") as f:
                pickle.dump(replies, f)  # not wire frames: the window may end before the run start
            seed = {"window_end_ms": issue_ms, "replies": [{"node": r.node, "arrive_ms": t, "bytes": wire_size(r),
                                                            "items": len(r.items)} for t, r in replies]}
    graph = dependency_graph(cache, "train")
    local = set(services.values())
    start = float(cache["window_bounds"][rows, 0].min()) + begin
    duration_s = segment["duration_s"] if segment else max(w.end_ms for node in windows for w in node) / 1000
    faults = [{"service": cache["service_vocab"][f["service"]], "name": f["service"], "type": f["type"],
               "t_f_ms": round(1000 * (f["start"] - start)), "end_ms": round(1000 * (f["end"] - start))}
              for f in cache["injections"][episode] if f["service"] in services]
    faults = [f for f in faults if f["end_ms"] > 0 and f["t_f_ms"] < 1000 * duration_s]
    run = {
        "episode": episode,
        "episode_name": cache["episode_names"][episode],
        "num_services": len(cache["service_vocab"]),
        "node_services": nodes,
        "service_names": {i: name for name, i in services.items()},
        "dependency_graph": {s: sorted(graph[s] & local) for s in sorted(local)},  # training traces
        "local_check": bool(raw_path and detector_path),
        "trained_models": bool(model_path),
        "faults": faults,  # ground truth, ms from the run start
        "case": segment,  # one fault case (start_s from the episode start), or None: the whole episode
        "seed_round": seed,  # case runs: the round before t_f given to the cloud (runtime.seed), or None
        "input_dims": {name: cache["input_dims"][name] for name, _ in CACHE_MODALITIES},
        "duration_s": duration_s,
    }
    (run_dir / "run.json").write_text(json.dumps(run, indent=2))
    return run


async def _run(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    cfg = load_config(run_dir / "config.json")
    run = json.loads((run_dir / "run.json").read_text())
    clock = Clock(args.t0)
    end_ms = round(1000 * (args.duration_s or run["duration_s"]))
    name = f"edge{args.node}" if args.role == "edge" else args.role
    log = EventLog(run_dir / "logs" / f"{name}.jsonl", name, clock)
    try:
        if args.role == "relay":
            relay = Relay(cfg.budget, cfg.queue_order, clock, log)
            await run_relay(relay, args.host, args.port, end_ms + 2000)
        elif args.role == "cloud":
            graph = {int(s): set(n) for s, n in run["dependency_graph"].items()}
            node_of = {s: n for n, services in enumerate(run["node_services"]) for s in services}
            diagnose = {}
            if run["trained_models"]:
                services = sorted(int(i) for i in run["service_names"])
                diagnose["diagnose"] = TrainedDiagnosis(load_model(run_dir / "model.pt", threads=1), services,
                                                        run["num_services"], cfg.routine_interval_s,
                                                        load_threshold(run_dir / "uncertain.json"))
            escalation = Escalation(cfg.escalation, graph, node_of,
                                    alarm_entry=not (cfg.alarm_escalation_off or cfg.periodic_full),
                                    round_entry=not cfg.periodic_full, fixed_suspects=cfg.fixed_suspects)
            case = run.get("case") or {}
            escalation.diagnosed.update({int(s): c for s, c in case.get("diagnosed", {}).items()})
            seed = []
            if run.get("seed_round"):
                with (run_dir / "seed.pkl").open("rb") as f:
                    seed = pickle.load(f)
            cloud = CloudNode(cfg, EvidenceStore(run["num_services"], STUB_DIM), clock, log, escalation,
                              **diagnose, round_phase_ms=case.get("round_phase_ms", 0), seed=seed)
            await cloud.run(args.relay_host, args.port, end_ms + 1000)
        else:
            with (run_dir / f"edge{args.node}.pkl").open("rb") as f:
                windows = pickle.load(f)
            dims = {m: run["input_dims"][key] for key, m in CACHE_MODALITIES}
            detector = None
            if run["local_check"] and not cfg.periodic_full:  # periodic_full: no local check (Exp 5)
                detector = joblib.load(run_dir / "detector.joblib")["detector"]
                if not isinstance(detector, MetricDetector):
                    raise ValueError("detector artifact does not contain a MetricDetector")
            names = {int(i): name for i, name in run["service_names"].items()}
            encoder = (TrainedEncoder(load_model(run_dir / "model.pt", threads=1)) if run["trained_models"]
                       else StubEncoder(dims, STUB_DIM, cfg.seeds[0]))
            live = None
            if cfg.live_items:
                with (run_dir / f"live{args.node}.pkl").open("rb") as f:
                    data = pickle.load(f)
                node_of = {s: n for n, services in enumerate(run["node_services"]) for s in services}
                live = LiveItems(args.node, node_of, run["node_services"][args.node], data,
                                 TemplateSeverity(load_minilm()), load_mantis())
                if "warm" in data:
                    live.history.update(data["warm"]["history"])
                    live.severity.cache.update(data["warm"]["templates"])
            edge = EdgeNode(args.node, WindowBuffer(windows, 1000 * cfg.buffer_s), encoder, clock, log, detector, names,
                            cfg.edge_check_interval_s, cfg.window_s, cfg.edge_fixed_level, live=live,
                            level_cap=cfg.level_cap)
            await edge.run(args.relay_host, args.port, end_ms + 1000)
    finally:
        log.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("role", choices=("prepare", "relay", "cloud", "edge"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--t0", type=float, help="run start, Unix seconds (shared by all processes)")
    parser.add_argument("--duration-s", type=float, help="default: the episode length")
    parser.add_argument("--node", type=int, default=0)
    parser.add_argument("--host", default="0.0.0.0", help="relay listen address")
    parser.add_argument("--relay-host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7700)
    args = parser.parse_args()
    if args.role == "prepare":
        print(json.dumps(prepare(args.cache, args.episode, args.config, Path(args.run_dir)), indent=2))
    else:
        asyncio.run(_run(args))


if __name__ == "__main__":
    main()
