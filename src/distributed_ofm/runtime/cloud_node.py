"""Cloud process: routine round scheduler, evidence store, diagnosis and escalation.

Routine rounds: every Tr the cloud names the window (end = issue time), gives each
node an equal byte share of what the link can carry until the deadline,
waits until the deadline and diagnoses on what the store holds.

Escalation: an alarm notice or a round diagnosis can start it (see
`cloud.escalation.manager`). While active, every De the cloud requests the
latest window from the nodes hosting the requested services; their budget is
an equal share of what the link carries until the reply deadline (the next
request). Routine rounds pause while an escalation is active; a round
issued before the escalation began still runs, and since escalation replies go
first in the queue it can arrive after its deadline; that is logged as late.
Each escalation request is diagnosed once: when every addressed node
has replied, or at the request deadline, whichever comes first. A request with
no reply by its deadline is logged and not diagnosed. Late replies are stored
and logged as late.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable

import numpy as np

from distributed_ofm.cloud.escalation.manager import Escalation, Verdict
from distributed_ofm.cloud.evidence_store import EvidenceStore
from distributed_ofm.config import DofmConfig
from distributed_ofm.protocol.messages import (
    AlarmNotice,
    EscalationRequest,
    EvidenceReply,
    Purpose,
    RoundRequest,
    decode,
    encode,
    wire_size,
)
from distributed_ofm.runtime.common import Clock, EventLog, connect, hello, read_frame, write_frame

Diagnosis = Callable[[np.ndarray, np.ndarray, np.ndarray], dict]


def input_ages(available: np.ndarray, age_ms: np.ndarray) -> dict[str, list]:
    """Per modality: [items available, median age s, max age s] of the diagnosis input."""
    out = {}
    for m, name in enumerate(("metrics", "logs", "traces")):
        ages = age_ms[available[:, m], m] / 1000
        out[name] = [len(ages), round(float(np.median(ages)), 1), round(float(ages.max()), 1)] if len(ages) else [0]
    return out


def stub_diagnosis(x: np.ndarray, available: np.ndarray, age_ms: np.ndarray) -> dict:
    """Diagnosis without a trained model (tests and deployment checks): no verdict."""
    return {"anomaly": None, "ranking": [], "uncertain": False}


class CloudNode:
    def __init__(self, cfg: DofmConfig, store: EvidenceStore, clock: Clock, log: EventLog,
                 escalation: Escalation, diagnose: Diagnosis = stub_diagnosis, round_phase_ms: int = 0,
                 seed: list[tuple[int, EvidenceReply]] = ()):
        """`round_phase_ms`: rounds at phase + k * Tr (fault case runs place t_f within Tr).
        `seed`: (arrival ms, reply) of the round before t_f that the run cannot hold (runtime.seed);
        stored at arrival, not diagnosed, not counted as received traffic."""
        self.cfg, self.store, self.clock, self.log = cfg, store, clock, log
        self.round_phase_ms = round_phase_ms
        self.seed = sorted(seed, key=lambda s: s[0])
        self.escalation, self.diagnose = escalation, diagnose
        self.round_deadlines: dict[int, int] = {}
        self.request_deadlines: dict[int, int] = {}
        self.awaiting: dict[int, set[int]] = {}  # open escalation request -> nodes yet to reply
        self.answered: set[int] = set()  # open requests with at least one reply
        self._request_timers: list[asyncio.Task] = []
        self.bytes_received = 0
        self.alarms: list[AlarmNotice] = []
        self._writer: asyncio.StreamWriter | None = None
        self._last_request_ms: int | None = None
        self.end_ms: int | None = None

    # --- messages out ---
    async def _send(self, msg) -> None:
        write_frame(self._writer, encode(msg))
        await self._writer.drain()

    def round_request(self, round_id: int, issue_ms: int) -> RoundRequest:
        deadline_ms = issue_ms + round(1000 * self.cfg.round_deadline_s)
        total = self.cfg.budget.bytes_between(issue_ms / 1000, deadline_ms / 1000)
        share = math.floor(total / self.cfg.edge_nodes)
        return RoundRequest(round_id, issue_ms, deadline_ms, tuple((n, share) for n in range(self.cfg.edge_nodes)))

    async def request_evidence(self) -> None:
        """Escalation requests for the latest window, one per involved node.

        Like rounds, no request is issued whose deadline falls after the run end.
        """
        now = self.clock.now_ms()
        deadline = now + 1000 * self.cfg.edge_check_interval_s
        if self.end_ms is not None and deadline > self.end_ms:
            return
        per_node = self.escalation.requests(now)
        if not per_node:
            return
        share = math.floor(self.cfg.budget.bytes_between(now / 1000, deadline / 1000) / len(per_node))
        for node, (request_id, items) in sorted(per_node.items()):
            request = EscalationRequest(request_id, node, now, deadline, share, items)
            self.request_deadlines[request_id] = deadline
            self.awaiting.setdefault(request_id, set()).add(node)
            await self._send(request)
            self.log.write("escalation_request", request=request_id, node=node, window_end_ms=now,
                           deadline_ms=deadline, budget_bytes=share, bytes=wire_size(request),
                           services=sorted({w.service for w in items}),
                           modalities=sorted({int(w.modality) for w in items}))
        self._last_request_ms = now
        self._request_timers.append(asyncio.create_task(self._close_request_at(request_id, deadline)))

    async def _close_request_at(self, request_id: int, deadline_ms: int) -> None:
        await self.clock.sleep_until(deadline_ms)
        await self.close_request(request_id)

    async def close_request(self, request_id: int) -> None:
        """Diagnose an escalation request once: all addressed nodes replied, or its deadline passed."""
        if self.awaiting.pop(request_id, None) is None:
            return  # already diagnosed
        if request_id not in self.answered:
            self.log.write("request_unanswered", request=request_id)
            return
        self.answered.discard(request_id)
        verdict = self._diagnose("escalation", request_id)
        await self._apply(self.escalation.on_verdict(verdict, "escalation", self.clock.now_ms()))

    # --- escalation bookkeeping ---
    async def _apply(self, events: list[dict]) -> None:
        for event in events:
            self.log.write(**event)
        if any(e["event"] in ("escalation_enter", "escalation_widen") for e in events):
            await self.request_evidence()

    def _diagnose(self, trigger: str, ref: int) -> Verdict:
        now = self.clock.now_ms()
        x, available, age = self.store.assemble(now)
        result = self.diagnose(x, available, age)
        verdict = Verdict(result.get("anomaly"), tuple(result.get("ranking", ())), bool(result.get("uncertain")),
                          result.get("fault"))
        self.log.write("diagnosis", trigger=trigger, ref=ref, available=int(available.sum()),
                       max_age_ms=int(age.max()), input_ages=input_ages(available, age),
                       newest_window_end_ms=int(now - age[available].min()) if available.any() else None,
                       anomaly=verdict.anomaly, top=list(verdict.ranking[:3]),
                       uncertain=verdict.uncertain, p_anomaly=result.get("p_anomaly"), fault=verdict.fault,
                       escalation_active=self.escalation.active)
        return verdict

    # --- messages in ---
    async def receive(self, reply: EvidenceReply, size: int) -> None:
        now = self.clock.now_ms()
        self.bytes_received += size
        self.store.put(reply)
        routine = reply.purpose == Purpose.ROUTINE
        deadline = (self.round_deadlines if routine else self.request_deadlines).get(reply.ref_id)
        self.log.write("reply_received", purpose="routine" if routine else "escalation",
                       **{"round" if routine else "request": reply.ref_id}, node=reply.node, bytes=size,
                       items=len(reply.items), late=deadline is not None and now > deadline)
        if not routine and reply.ref_id in self.awaiting:
            self.answered.add(reply.ref_id)
            self.awaiting[reply.ref_id].discard(reply.node)
            if not self.awaiting[reply.ref_id]:
                await self.close_request(reply.ref_id)

    async def receive_alarm(self, notice: AlarmNotice, size: int) -> None:
        self.bytes_received += size
        self.alarms.append(notice)
        self.log.write("alarm_received", node=notice.node, service=notice.service, bytes=size,
                       window_end_ms=notice.window_end_ms, score=round(notice.score, 4))
        await self._apply(self.escalation.on_alarm(notice.service, self.clock.now_ms()))

    async def finish_round(self, round_id: int) -> None:
        verdict = self._diagnose("round", round_id)
        await self._apply(self.escalation.on_verdict(verdict, "round", self.clock.now_ms()))

    # --- process ---
    async def run(self, host: str, port: int, end_ms: int) -> None:
        self.end_ms = end_ms
        reader, self._writer = await connect(host, port, hello("cloud"))

        async def listen() -> None:
            while True:
                frame = await read_frame(reader)
                msg = decode(frame)
                if isinstance(msg, EvidenceReply):
                    await self.receive(msg, len(frame))
                elif isinstance(msg, AlarmNotice):
                    await self.receive_alarm(msg, len(frame))

        async def finish_at(round_id: int, deadline_ms: int) -> None:
            await self.clock.sleep_until(deadline_ms)
            await self.finish_round(round_id)

        async def rounds() -> None:
            pending = []
            tr_ms = 1000 * self.cfg.routine_interval_s
            first = math.ceil((1000 * self.cfg.window_s - self.round_phase_ms) / tr_ms)  # first full window
            round_id = max(first, 0)
            while (issue_ms := self.round_phase_ms + round_id * tr_ms) + 1000 * self.cfg.round_deadline_s <= end_ms:
                await self.clock.sleep_until(issue_ms)
                if self.escalation.active:  # rounds pause during an escalation
                    self.log.write("round_paused", round=round_id, window_end_ms=issue_ms)
                    round_id += 1
                    continue
                request = self.round_request(round_id, issue_ms)
                self.round_deadlines[round_id] = request.deadline_ms
                await self._send(request)
                self.log.write("round_request", round=round_id, window_end_ms=issue_ms,
                               deadline_ms=request.deadline_ms, shares=request.shares, bytes=wire_size(request))
                pending.append(asyncio.create_task(finish_at(round_id, request.deadline_ms)))
                round_id += 1
            await asyncio.gather(*pending)

        async def escalate() -> None:
            """While active, request again De after the previous request; check the time limit each second."""
            de_ms = 1000 * self.cfg.edge_check_interval_s
            t = 1000
            while t <= end_ms:
                await self.clock.sleep_until(t)
                now = self.clock.now_ms()
                await self._apply(self.escalation.on_tick(now))
                if self.escalation.active and self._last_request_ms is not None \
                        and now >= self._last_request_ms + de_ms:
                    await self.request_evidence()
                t += 1000
                if self.escalation.active and self._last_request_ms is not None:
                    t = max(min(t, self._last_request_ms + de_ms), now + 1)

        async def seeded() -> None:
            for arrive_ms, reply in self.seed:
                if arrive_ms > end_ms:
                    self.log.write("seed_dropped", node=reply.node, window_end_ms=reply.window_end_ms,
                                   arrive_ms=arrive_ms, bytes=wire_size(reply))
                    continue
                await self.clock.sleep_until(arrive_ms)
                self.store.put(reply)
                self.log.write("seed_stored", node=reply.node, window_end_ms=reply.window_end_ms,
                               arrive_ms=arrive_ms, bytes=wire_size(reply), items=len(reply.items))

        tasks = [asyncio.create_task(t) for t in (listen(), rounds(), escalate(), seeded())]
        await self.clock.sleep_until(end_ms)
        for task in tasks:
            error = task.exception() if task.done() else None
            if error is not None:  # the relay outlives every node: a closed link is a failure
                raise RuntimeError("cloud stopped") from error
            task.cancel()
        for timer in self._request_timers:
            timer.cancel()
        self._writer.close()
        self.log.write("stopped", bytes_received=self.bytes_received)
