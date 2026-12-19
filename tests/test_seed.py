"""Case runs: the routine round before t_f that the run cannot hold (runtime.seed)."""

import asyncio
import json
import time

import numpy as np

from distributed_ofm.cloud.escalation.manager import Escalation
from distributed_ofm.cloud.evidence_store import EvidenceStore
from distributed_ofm.config import BudgetProfile, DofmConfig
from distributed_ofm.edge.telemetry import StubEncoder, Window
from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import Purpose, wire_size
from distributed_ofm.runtime.cloud_node import CloudNode
from distributed_ofm.runtime.common import Clock, EventLog
from distributed_ofm.runtime.relay import Relay, run_relay
from distributed_ofm.runtime.seed import seed_replies

DIMS = {Modality.METRICS: 4, Modality.LOGS: 20, Modality.TRACES: 64}


def _cfg(rate, **kw):
    return DofmConfig(window_s=60, edge_check_interval_s=15, routine_interval_s=60, budget=BudgetProfile(rate),
                      edge_nodes=2, **kw)


def _windows(node, services, end_ms):
    cells = {(s, m): np.ones(DIMS[m], np.float32) * (s + 1) for s in services for m in Modality}
    return [Window(e, cells) for e in (end_ms - 15_000, end_ms, end_ms + 15_000)]


def test_seed_round_uses_the_controller_and_the_link():
    nodes = [_windows(0, [0, 1, 2], -30_000), _windows(1, [3, 4], -30_000)]
    encoder = StubEncoder(DIMS, 256, 42)
    ample = seed_replies(_cfg(30_000, level_cap=(8, 2)), nodes, -30_000, encoder)
    assert [r.node for _, r in ample] == [0, 1]
    assert all(r.purpose == Purpose.ROUTINE and r.window_end_ms == -30_000 for _, r in ample)
    assert all((i.length, i.bits) == (8, 2) for _, r in ample for i in r.items) and len(ample[0][1].items) == 9
    sizes = [wire_size(r) for _, r in ample]
    assert [t for t, _ in ample] == [-30_000 + int(np.ceil(1000 * sum(sizes[:k + 1]) / 30_000)) for k in range(2)]
    # 2 B/s: each node's 30 s share fits only a few items, metrics first
    limited = seed_replies(_cfg(2, level_cap=(8, 2)), nodes, -30_000, encoder)
    assert limited and all({i.modality for i in r.items} == {Modality.METRICS} for _, r in limited)
    # fixed full precision on that link arrives long after
    full = seed_replies(_cfg(2, fixed_fidelity=(256, 32)), nodes, -30_000, encoder)
    assert min(t for t, _ in full) > 3_600_000


def test_cloud_stores_seeded_replies_at_arrival_without_diagnosis(tmp_path):
    cfg = _cfg(30_000, level_cap=(8, 2))
    nodes = [_windows(0, [0, 1], 0), _windows(1, [2], 0)]
    replies = seed_replies(cfg, nodes, 0, StubEncoder(DIMS, 256, 42))
    seed = [(300, replies[0][1]), (99_000, replies[1][1])]  # the second arrives after the run

    async def scenario():
        clock = Clock(time.time() + 0.2)
        logs = {n: EventLog(tmp_path / f"{n}.jsonl", n, clock) for n in ("relay", "cloud")}
        relay = Relay(cfg.budget, cfg.queue_order, clock, logs["relay"])
        started = asyncio.Event()
        relay_task = asyncio.create_task(run_relay(relay, "127.0.0.1", 0, 1_400, started))
        await started.wait()
        cloud = CloudNode(cfg, EvidenceStore(3, 256), clock, logs["cloud"], Escalation(cfg.escalation, {}, {}),
                          seed=seed)
        await asyncio.gather(cloud.run("127.0.0.1", relay.port, 1_000), relay_task)
        for log in logs.values():
            log.close()
        return cloud

    cloud = asyncio.run(scenario())
    events = [json.loads(line) for line in (tmp_path / "cloud.jsonl").read_text().splitlines()]
    stored = [e for e in events if e["event"] == "seed_stored"]
    assert [(e["node"], e["t_ms"] >= 300) for e in stored] == [(0, True)]
    assert [e["node"] for e in events if e["event"] == "seed_dropped"] == [1]
    assert not [e for e in events if e["event"] in ("diagnosis", "reply_received")]
    assert {s for s, _ in cloud.store.items} == {0, 1} and cloud.bytes_received == 0
