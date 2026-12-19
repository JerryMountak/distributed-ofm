import asyncio
import json
import time

import numpy as np
import pytest

from distributed_ofm.cloud.escalation.manager import Escalation
from distributed_ofm.cloud.evidence_store import EvidenceStore
from distributed_ofm.config import BudgetProfile, CapacityDrop, DofmConfig
from distributed_ofm.edge.detector import AlarmConfig, AlarmLayer, DetectorOutput
from distributed_ofm.edge.round_controller import LEVELS, REPLY_BASE, allocate
from distributed_ofm.edge.telemetry import StubEncoder, Window, WindowBuffer
from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import (
    AlarmNotice,
    EvidenceItem,
    EvidenceReply,
    Purpose,
    encode,
    item_wire_size,
    uplink_class,
)
from distributed_ofm.runtime.cloud_node import CloudNode
from distributed_ofm.runtime.common import Clock, EventLog
from distributed_ofm.runtime.edge_node import EdgeNode
from distributed_ofm.runtime.relay import Relay, run_relay

DIMS = {Modality.METRICS: 4, Modality.LOGS: 5, Modality.TRACES: 6}


def test_controller_uses_richest_uniform_level_that_fits():
    wanted = list(range(6))
    budget = REPLY_BASE + 6 * item_wire_size(64, 8) + 5
    plan = allocate(wanted, budget)
    assert [item for item, _, _ in plan] == wanted
    assert len({(n, b) for _, n, b in plan}) == 1
    assert REPLY_BASE + sum(item_wire_size(n, b) for _, n, b in plan) <= budget
    richer = [lb for lb in LEVELS if item_wire_size(*lb) > item_wire_size(*plan[0][1:])]
    assert all(REPLY_BASE + 6 * item_wire_size(*lb) > budget for lb in richer)


def test_controller_sends_priority_items_at_minimum_when_nothing_fits():
    cheapest = item_wire_size(*LEVELS[0])
    plan = allocate(list("abcdef"), REPLY_BASE + 2 * cheapest + 1)
    assert plan == [("a", *LEVELS[0]), ("b", *LEVELS[0])]
    assert allocate(list("ab"), REPLY_BASE) == []


def test_buffer_serves_latest_released_window_and_drops_old_ones():
    windows = [Window(end, {}) for end in (1000, 2000, 3000, 4000)]
    buffer = WindowBuffer(windows, retention_ms=2500)
    assert buffer.lookup(5000, now_ms=2500).end_ms == 2000  # 3000 not released yet
    assert buffer.lookup(1500, now_ms=2500).end_ms == 1000
    assert buffer.lookup(1500, now_ms=4000) is None  # 1000 is older than retention
    assert buffer.lookup(4000, now_ms=4000).end_ms == 4000


def test_capacity_profile_integrates_through_the_drop():
    budget = BudgetProfile(1000, CapacityDrop(start_s=10, depth=0.5, duration_s=10))
    assert budget.bytes_between(5, 25) == 5 * 1000 + 10 * 500 + 5 * 1000
    assert budget.finish_time(9, 1500) == pytest.approx(11)
    assert budget.finish_time(0, 500) == pytest.approx(0.5)


def test_uplink_class_follows_message_and_purpose():
    reply = EvidenceReply(1, Purpose.ESCALATION, 0, 0, ())
    assert uplink_class(encode(reply)) == "escalation"
    assert uplink_class(encode(EvidenceReply(1, Purpose.ROUTINE, 0, 0, ()))) == "routine"
    assert uplink_class(encode(AlarmNotice(1, 2, 3, 0.5))) == "alarm"


def test_store_keeps_latest_window_and_reports_ages():
    store = EvidenceStore(num_services=2, dim=8)
    item = EvidenceItem.from_vector(np.ones(8), 1, Modality.LOGS, 4, 8)
    store.put(EvidenceReply(0, Purpose.ROUTINE, 2, 2000, (item,)))
    store.put(EvidenceReply(0, Purpose.ROUTINE, 1, 1000, (item,)))  # older, ignored
    x, available, age = store.assemble(now_ms=2500)
    assert available.sum() == 1 and available[1, 1]
    assert age[1, 1] == 500 and age[0, 0] == -1
    assert np.allclose(x[1, 1, :4], 1) and not x[1, 1, 4:].any()


def _synthetic_windows(service: int, count: int) -> list[Window]:
    rng = np.random.default_rng(service)
    return [
        Window(1000 * k, {(service, m): rng.standard_normal(d).astype(np.float32) for m, d in DIMS.items()},
               {service: np.zeros((3, 2), np.float32)})
        for k in range(1, count + 1)
    ]


class ScriptedDetector:
    """Real alarm layer (k of n, hysteresis) over scripted scores per check."""

    def __init__(self, scores: list[float], name: str, config=AlarmConfig(k=2, n=3)):
        self.scores, self.name = scores, name
        self.layer = AlarmLayer(config, {name: (0.5, 0.25)})

    def step(self, tick: int, windows: dict) -> DetectorOutput:
        assert set(windows) == {self.name}
        return self.layer.step(tick, {self.name: self.scores[tick]})


def test_local_check_sends_one_notice_per_rising_alarm(tmp_path):
    clock = Clock(time.time() - 100)
    log = EventLog(tmp_path / "edge.jsonl", "edge0", clock)
    scores = [0.6, 0.6, 0.1, 0.6, 0.6, 0.6, 0.3, 0.6]  # rise, clear, rise, stays firing above lo
    edge = EdgeNode(0, WindowBuffer(_synthetic_windows(7, 3), 1_000_000), StubEncoder(DIMS, 8), clock, log,
                    ScriptedDetector(scores, "svc"), {7: "svc"})
    notices = [edge.local_check() for _ in scores]
    log.close()
    assert [len(n) for n in notices] == [0, 1, 0, 0, 1, 0, 0, 0]
    first = notices[1][0]
    assert (first.node, first.service, first.window_end_ms, first.score) == (0, 7, 3000, pytest.approx(0.6))
    assert edge.encoder.runs == {}  # the local check never runs encoders


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_routine_rounds_end_to_end(tmp_path):
    cfg = DofmConfig(window_s=1, edge_check_interval_s=1, routine_interval_s=1,
                     budget=BudgetProfile(2000), edge_nodes=3)
    end_ms = 3600

    async def scenario():
        clock = Clock(time.time() + 0.3)
        logs = {name: EventLog(tmp_path / f"{name}.jsonl", name, clock)
                for name in ("relay", "cloud", "edge0", "edge1", "edge2")}
        relay = Relay(cfg.budget, cfg.queue_order, clock, logs["relay"])
        started = asyncio.Event()
        relay_task = asyncio.create_task(run_relay(relay, "127.0.0.1", 0, end_ms + 400, started))
        await started.wait()
        cloud = CloudNode(cfg, EvidenceStore(3, 256), clock, logs["cloud"],
                          Escalation(cfg.escalation, {0: set(), 1: set(), 2: set()}, {0: 0, 1: 1, 2: 2}))
        cloud_task = asyncio.create_task(cloud.run("127.0.0.1", relay.port, end_ms))
        await asyncio.sleep(0.05)  # cloud registers before the edges
        scripts = {0: [0.0] * 4, 1: [0.9, 0.9, 0.9, 0.9], 2: [0.0] * 4}  # node 1 rises at its 2nd check
        edges = [EdgeNode(n, WindowBuffer(_synthetic_windows(n, 4), 1000 * cfg.buffer_s),
                          StubEncoder(DIMS, 256, 42), clock, logs[f"edge{n}"],
                          ScriptedDetector(scripts[n], f"s{n}"), {n: f"s{n}"}, 1, 1) for n in range(3)]
        await asyncio.gather(cloud_task, *(e.run("127.0.0.1", relay.port, end_ms) for e in edges), relay_task)
        for log in logs.values():
            log.close()
        return cloud, edges

    cloud, edges = asyncio.run(scenario())
    events = {name: _read(tmp_path / f"{name}.jsonl") for name in ("relay", "cloud", "edge0", "edge1", "edge2")}
    requests = [e for e in events["cloud"] if e["event"] == "round_request"]
    paused = [e for e in events["cloud"] if e["event"] == "round_paused"]
    issued = [r["round"] for r in requests]
    assert sorted(issued + [p["round"] for p in paused]) == [1, 2, 3]
    assert 1 in issued and 3 not in issued  # node 1 alarms at 2 s; the escalation never ends (stub)
    assert all(r["window_end_ms"] == 1000 * r["round"] for r in requests + paused)
    enter_ms = next(e["t_ms"] for e in events["cloud"] if e["event"] == "escalation_enter")
    assert all(p["t_ms"] >= enter_ms for p in paused) and all(r["t_ms"] < enter_ms for r in requests)  # rounds pause during an escalation
    assert [d["ref"] for d in events["cloud"] if d["event"] == "diagnosis" and d["trigger"] == "round"] == issued

    for n, edge in enumerate(edges):
        replies = [e for e in events[f"edge{n}"] if e["event"] == "reply_sent"]
        routine = [r for r in replies if r["purpose"] == "routine"]
        assert [r["round"] for r in routine] == issued
        assert all(r["window_end_ms"] == 1000 * r["round"] for r in routine)
        assert all(r["bytes"] <= r["budget_bytes"] for r in replies)
        assert any(r["purpose"] == "escalation" for r in replies) == (n == 1)  # the alarming node
        alarms = [e for e in events[f"edge{n}"] if e["event"] == "alarm_sent"]
        assert len(alarms) == (n == 1)
        relayed = [e for e in events["relay"] if e["event"] == "uplink" and e["node"] == n]
        received = [e for e in events["cloud"] if e["event"] in ("reply_received", "alarm_received")
                    and e["node"] == n]
        assert sum(r["bytes"] for r in replies + alarms) == sum(r["bytes"] for r in relayed) == edge.bytes_sent
        assert sum(r["bytes"] for r in received) == edge.bytes_sent
        assert not any(r["late"] for r in received if r["event"] == "reply_received" and r["purpose"] == "escalation")
        escalation_start = min(e["t_ms"] for e in events["cloud"] if e["event"] == "escalation_request")
        deadlines = {e["round"]: e["deadline_ms"] for e in events["cloud"] if e["event"] == "round_request"}
        # escalation replies go first, so only rounds still open when escalation began may be late
        assert all(deadlines[r["round"]] > escalation_start for r in received if r.get("late"))
        assert {k: v for k, v in edge.encoder.runs.items() if k[1] == "routine"} == \
            {(m.name.lower(), "routine"): sum(len(r["items"]) for r in routine) // 3 for m in DIMS}
    assert cloud.bytes_received == sum(edge.bytes_sent for edge in edges)
    assert [(a.node, a.service, a.window_end_ms) for a in cloud.alarms] == [(1, 1, 2000)]
    kinds = [e["kind"] for e in events["relay"] if e["event"] == "uplink"]
    assert kinds.count("alarm") == 1 and kinds.count("escalation") >= 1
    assert [e["trigger"] for e in events["cloud"] if e["event"] == "escalation_enter"] == ["alarm"]
    escalation_diagnoses = [e for e in events["cloud"] if e["event"] == "diagnosis" and e["trigger"] == "escalation"]
    assert len(escalation_diagnoses) == kinds.count("escalation")  # every escalation request is diagnosed
    uplink = [e for e in events["relay"] if e["event"] == "uplink"]
    for frame in uplink:  # serialized at the configured rate
        assert frame["end_ms"] - frame["start_ms"] == pytest.approx(frame["bytes"] / 2, abs=2)
