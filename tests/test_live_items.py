"""Live items: mergeable caller views, the CallerView message, and a run where every
node's items wait for the other nodes' views (exact equality with the cache: scripts/check_live_items.py)."""

import asyncio
import json
import time

import numpy as np

from distributed_ofm.cloud.escalation.manager import Escalation
from distributed_ofm.cloud.evidence_store import EvidenceStore
from distributed_ofm.config import BudgetProfile, DofmConfig
from distributed_ofm.edge.features import TemplateSeverity, caller_sums, callee_from_sums, merge_sums
from distributed_ofm.edge.live_items import LiveItems
from distributed_ofm.edge.telemetry import StubEncoder, Window, WindowBuffer
from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import CallerView, decode, encode, wire_size
from distributed_ofm.runtime.cloud_node import CloudNode
from distributed_ofm.runtime.common import Clock, EventLog
from distributed_ofm.runtime.edge_node import EdgeNode
from distributed_ofm.runtime.relay import Relay, run_relay

DIMS = {Modality.METRICS: 4, Modality.LOGS: 20, Modality.TRACES: 64}


def test_caller_view_round_trip():
    view = CallerView(1, 2, 75_000, ((4, (3.0, 9.5, 4.0, 2.0, 1.5, 1.0, 0.0)), (7, (0.0, 0.0, -np.inf, 0, 0, -np.inf, 0))))
    frame = encode(view)
    assert decode(frame) == view and wire_size(view) == len(frame)


def test_views_of_several_callers_merge_to_the_all_callers_statistics():
    rng = np.random.default_rng(0)
    records = [(float(rng.uniform(0, 3)), int(rng.integers(0, 2)), float(rng.uniform(1, 9)),
                float(rng.uniform(0, 1)) if rng.random() < 0.7 else np.nan, bool(rng.random() < 0.2))
               for _ in range(200)]
    windows = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]  # the last one is empty
    whole = caller_sums(records, windows)
    parts = [caller_sums(records[:80], windows), caller_sums(records[80:], windows)]
    for callee in whole:
        merged = merge_sums([p[callee] for p in parts if callee in p])
        assert np.allclose(callee_from_sums(merged), callee_from_sums(whole[callee]), equal_nan=True)
    stats = callee_from_sums(whole[0])
    assert stats[3, 0] == 0 and np.isnan(stats[3, 1:]).all()  # no calls: calls = 0, the rest not observed


def _node_data(n: int, count: int) -> dict:
    """Service n on node n logs and serves every second and calls service (n + 1) % 3."""
    ts = np.array([k + 0.5 for k in range(count)])
    spans = np.array([[k + 0.4, 2.0, 3.0, 0, np.nan, 0, 1] for k in range(count)])
    clients = [(k + 0.25, (n + 1) % 3, 5.0, 1.0, False) for k in range(count)]
    return {"logs": {n: (ts, [f"GET /x took {k} ms" for k in range(count)])}, "spans": {n: spans},
            "clients": clients, "called": [0, 1, 2]}


def test_live_rounds_wait_for_every_nodes_caller_view(tmp_path):
    cfg = DofmConfig(window_s=1, edge_check_interval_s=1, routine_interval_s=1, budget=BudgetProfile(20_000),
                     edge_nodes=3)
    end_ms, count = 3600, 4
    node_of = {0: 0, 1: 1, 2: 2}

    async def scenario():
        clock = Clock(time.time() + 0.3)
        logs = {name: EventLog(tmp_path / f"{name}.jsonl", name, clock)
                for name in ("relay", "cloud", "edge0", "edge1", "edge2")}
        relay = Relay(cfg.budget, cfg.queue_order, clock, logs["relay"])
        started = asyncio.Event()
        relay_task = asyncio.create_task(run_relay(relay, "127.0.0.1", 0, end_ms + 400, started))
        await started.wait()
        cloud = CloudNode(cfg, EvidenceStore(3, 256), clock, logs["cloud"],
                          Escalation(cfg.escalation, {0: set(), 1: set(), 2: set()}, node_of))
        cloud_task = asyncio.create_task(cloud.run("127.0.0.1", relay.port, end_ms))
        await asyncio.sleep(0.05)
        edges = []
        for n in range(3):
            windows = [Window(1000 * k, {(n, m): None for m in Modality}, {n: np.ones((5, 2), np.float32)},
                              (k - 1.0, float(k))) for k in range(1, count + 1)]
            live = LiveItems(n, node_of, [n], _node_data(n, count),
                             TemplateSeverity(lambda texts: np.ones((len(texts), 4)) / 2), lambda raw: np.ones(4))
            edges.append(EdgeNode(n, WindowBuffer(windows, 1000 * cfg.buffer_s), StubEncoder(DIMS, 256, 42), clock,
                                  logs[f"edge{n}"], None, {n: f"s{n}"}, 1, 1, live=live))
        await asyncio.gather(cloud_task, *(e.run("127.0.0.1", relay.port, end_ms) for e in edges), relay_task)
        for log in logs.values():
            log.close()
        return edges

    edges = asyncio.run(scenario())
    events = {name: [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
              for name in ("relay", "cloud", "edge0", "edge1", "edge2")}
    links = [e for e in events["relay"] if e["event"] == "edge_link"]
    assert len(links) == 3 * 2 * 3  # windows 1-3 s: each node to each other node
    for n, edge in enumerate(edges):
        own = events[f"edge{n}"]
        assert not [e for e in own if e["event"] in ("caller_view_missing", "caller_view_late")]
        replies = [e for e in own if e["event"] == "reply_sent" and e["purpose"] == "routine"]
        assert [r["round"] for r in replies] == [1, 2, 3]
        assert all(len(r["items"]) == 3 for r in replies)
        assert edge.live.closed >= {1000, 2000, 3000}
        assert edge.edge_link_bytes == sum(e["bytes"] for e in links if e["from_node"] == n)
        # node n's service is called from node n - 1: the caller view arrived and was merged
        _, _, trace = edge.live.history[n][-1]
        assert trace[10] == 1  # one call per window
