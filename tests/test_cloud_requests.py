"""The cloud diagnoses each escalation request once."""

import asyncio
import json
import time

from distributed_ofm.cloud.escalation.manager import Escalation
from distributed_ofm.cloud.evidence_store import EvidenceStore
from distributed_ofm.config import BudgetProfile, DofmConfig, EscalationLimits
from distributed_ofm.protocol.messages import EvidenceReply, Purpose
from distributed_ofm.runtime.cloud_node import CloudNode, stub_diagnosis
from distributed_ofm.runtime.common import Clock, EventLog

GRAPH = {0: {1, 2}, 1: {0}, 2: {0}}  # service 0 and its neighbours, one per node
NODE_OF = {0: 0, 1: 1, 2: 2}


class _Writer:
    def write(self, data: bytes) -> None:
        pass

    async def drain(self) -> None:
        pass


async def _run(tmp_path, replying_nodes: list[int]) -> list[dict]:
    clock = Clock(time.time())
    log = EventLog(tmp_path / "cloud.jsonl", "cloud", clock)
    cfg = DofmConfig(window_s=60, edge_check_interval_s=1, routine_interval_s=60,
                     budget=BudgetProfile(1000), edge_nodes=3)
    cloud = CloudNode(cfg, EvidenceStore(3, 256), clock, log, Escalation(EscalationLimits(), GRAPH, NODE_OF),
                      diagnose=stub_diagnosis)
    cloud._writer = _Writer()
    await cloud._apply(cloud.escalation.on_alarm(0, clock.now_ms()))  # enter: one request to 3 nodes
    request_id = next(iter(cloud.awaiting))
    for node in replying_nodes:
        await cloud.receive(EvidenceReply(node, Purpose.ESCALATION, request_id, 0, ()), 10)
    await asyncio.sleep(1.1)  # past the request deadline (De = 1 s)
    for timer in cloud._request_timers:
        timer.cancel()
    log.close()
    return [json.loads(line) for line in (tmp_path / "cloud.jsonl").read_text().splitlines()]


def _diagnoses(events: list[dict]) -> list[dict]:
    return [e for e in events if e["event"] == "diagnosis"]


def test_one_diagnosis_after_all_replies(tmp_path):
    events = asyncio.run(_run(tmp_path, [0, 1, 2]))
    diagnoses = _diagnoses(events)
    assert len(diagnoses) == 1
    last_reply = max(e["t_ms"] for e in events if e["event"] == "reply_received")
    assert diagnoses[0]["t_ms"] - last_reply < 100  # right after the last reply, not at the deadline


def test_missing_reply_diagnosed_once_at_deadline(tmp_path):
    events = asyncio.run(_run(tmp_path, [0, 2]))
    diagnoses = _diagnoses(events)
    assert len(diagnoses) == 1
    deadline = next(e["deadline_ms"] for e in events if e["event"] == "escalation_request")
    assert diagnoses[0]["t_ms"] >= deadline


def test_unanswered_request_is_not_diagnosed(tmp_path):
    events = asyncio.run(_run(tmp_path, []))
    assert _diagnoses(events) == []
    assert [e["event"] for e in events].count("request_unanswered") == 1
