"""Edge node process: local check, and replies to routine rounds and escalation requests.

Local check: every De the detector scores the latest raw metric window of each
local service; a rising alarm edge (k-of-n with hysteresis, the debounce)
sends one AlarmNotice (service, score, window end; no evidence). Otherwise the
local check sends nothing.

Routine rounds and escalation requests are answered from the window buffer.
Encoders run only for items a request asks for and the controller keeps;
runs are counted per modality and purpose (routine or escalation).

Live items (`live_items`): at every window end the node computes its
services' statistics and sends its caller views to the other nodes of the
site (`CallerView`, not the uplink); a request waits until the window has
every node's view (at most PEER_WAIT_S), then items are built from raw
telemetry. Otherwise the cached items of the window are replayed.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Protocol

import numpy as np

from distributed_ofm.edge.detector import DetectorOutput
from distributed_ofm.edge.live_items import LiveItems
from distributed_ofm.edge.round_controller import allocate
from distributed_ofm.edge.telemetry import StubEncoder, WindowBuffer
from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import (
    AlarmNotice,
    CallerView,
    EscalationRequest,
    EvidenceItem,
    EvidenceReply,
    Purpose,
    RoundRequest,
    decode,
    encode,
    wire_size,
)
from distributed_ofm.runtime.common import Clock, EventLog, connect, hello, read_frame, write_frame


PEER_WAIT_S = 5.0  # longest wait for the other nodes' caller views of a requested window


class Detector(Protocol):
    def step(self, tick: int, windows: dict) -> DetectorOutput: ...



def routine_wanted(window) -> list:
    """A routine round's cells in priority order: every service's metrics first, so a share
    that cannot carry the whole round still covers every service."""
    return sorted(window.cells, key=lambda cell: (cell[1] != Modality.METRICS, cell))

class EdgeNode:
    def __init__(self, node: int, buffer: WindowBuffer, encoder: StubEncoder, clock: Clock, log: EventLog,
                 detector: Detector | None = None, service_names: dict[int, str] | None = None,
                 check_interval_s: int = 15, window_s: int = 60, fixed_level: tuple[int, int] | None = None,
                 live: LiveItems | None = None, level_cap: tuple[int, int] | None = None):
        self.node, self.buffer, self.encoder = node, buffer, encoder
        self.clock, self.log = clock, log
        self.detector, self.names = detector, service_names or {}
        self.check_interval_s, self.window_s = check_interval_s, window_s
        self.fixed_level = fixed_level  # comparison switches; None = controller
        self.level_cap = level_cap  # richest level the controller may choose
        self.live = live
        self.bytes_sent = 0  # uplink
        self.edge_link_bytes = 0  # caller views to other nodes of the site
        self._checks = 0
        self._live_after = -1  # end of the last window whose statistics were computed
        self._closed: dict[int, asyncio.Event] = {}

    def local_check(self) -> list[AlarmNotice]:
        """Score the latest raw metric window of each local service; notices for rising alarms."""
        now = self.clock.now_ms()
        window = self.buffer.lookup(now, now)
        if window is None or not window.raw_metrics:
            return []
        indices = {self.names[s]: s for s in window.raw_metrics}
        started = time.perf_counter()
        output = self.detector.step(self._checks, {name: window.raw_metrics[s] for name, s in indices.items()})
        detector_ms = round(1000 * (time.perf_counter() - started), 3)
        self._checks += 1
        notices = [AlarmNotice(self.node, indices[name], window.end_ms, output.smoothed[name])
                   for name in sorted(output.fired_now)]
        self.log.write("local_check", window_end_ms=window.end_ms, detector_ms=detector_ms,
                       firing=sorted(indices[n] for n in output.firing),
                       max_score=round(max(output.smoothed.values(), default=0.0), 4))
        for notice in notices:
            self.log.write("alarm_sent", service=notice.service, window_end_ms=notice.window_end_ms,
                           score=round(notice.score, 4), bytes=wire_size(notice))
        return notices

    # --- live items ---
    def _live_stats(self) -> list[CallerView]:
        """Statistics of every window released since the last call; caller views for the other nodes."""
        views = []
        for window in self.buffer.released_after(self._live_after, self.clock.now_ms()):
            runs, started = self.live.severity.encoder_runs, time.perf_counter()
            per_node = self.live.tick(window.end_ms, *window.bounds)
            stats_ms = 1000 * (time.perf_counter() - started)
            self._live_after = window.end_ms
            sent = [CallerView(self.node, to, window.end_ms,
                               tuple((callee, tuple(map(float, x))) for callee, x in sorted(sums.items())))
                    for to, sums in sorted(per_node.items())]
            self.log.write("live_stats", window_end_ms=window.end_ms, stats_ms=round(stats_ms, 3),
                           minilm_runs=self.live.severity.encoder_runs - runs,
                           view_bytes=sum(wire_size(v) for v in sent))
            views += sent
            self._try_close(window.end_ms)
        return views

    def _try_close(self, key: int) -> None:
        if self.live.complete(key):
            self.live.close(key)
            self._closed.setdefault(key, asyncio.Event()).set()

    async def _send_views(self, writer: asyncio.StreamWriter, views: list[CallerView]) -> None:
        for view in views:
            frame = encode(view)
            write_frame(writer, frame)
            await writer.drain()
            self.edge_link_bytes += len(frame)

    def _receive_view(self, view: CallerView) -> None:
        sums = {callee: np.array(x) for callee, x in view.sums}
        if self.live.receive(view.window_end_ms, view.from_node, sums):
            self._try_close(view.window_end_ms)
        else:
            self.log.write("caller_view_late", window_end_ms=view.window_end_ms, from_node=view.from_node)

    async def _window_ready(self, writer: asyncio.StreamWriter, window_end_ms: int) -> None:
        """Wait until the window holds every node's caller view; close it with what came after PEER_WAIT_S."""
        await self._send_views(writer, self._live_stats())  # the request may come before this node's tick
        window = self.buffer.lookup(window_end_ms, self.clock.now_ms())
        if window is None or window.end_ms in self.live.closed:
            return
        try:
            await asyncio.wait_for(self._closed.setdefault(window.end_ms, asyncio.Event()).wait(), PEER_WAIT_S)
        except TimeoutError:
            missing = sorted(self.live.nodes - self.live.open[window.end_ms]["from"])
            self.log.write("caller_view_missing", window_end_ms=window.end_ms, nodes=missing)
            self.live.close(window.end_ms)

    def _reply(self, purpose: Purpose, ref: int, window, wanted: list, budget: int,
               **log_fields) -> EvidenceReply | None:
        """Encode the controller's choice among `wanted` cells (priority order) within `budget`.

        Nothing is sent when no item fits the budget.
        """
        name = "routine" if purpose == Purpose.ROUTINE else "escalation"
        started = time.perf_counter()
        plan = allocate(wanted, budget, self.fixed_level, self.level_cap)
        controller_ms = 1000 * (time.perf_counter() - started)
        if not plan:
            self.log.write("reply_empty", purpose=name, **log_fields, budget_bytes=budget, wanted=len(wanted))
            return None
        projector_s = quantize_s = mantis_s = features_s = 0.0
        items = []
        for (s, m), length, bits in plan:
            t_in = time.perf_counter()
            cell = (self.live.vector(s, m, window.end_ms, window.raw_metrics.get(s)) if self.live is not None
                    else window.cells[(s, m)])
            t0 = time.perf_counter()
            if m == Modality.METRICS:
                mantis_s += t0 - t_in
            else:
                features_s += t0 - t_in
            vector = self.encoder.encode(m, cell, name)
            t1 = time.perf_counter()
            items.append(EvidenceItem.from_vector(vector, s, m, length, bits))  # prefix + quantization
            projector_s, quantize_s = projector_s + t1 - t0, quantize_s + time.perf_counter() - t1
        reply = EvidenceReply(self.node, purpose, ref, window.end_ms, tuple(items))
        self.log.write(
            "reply_sent", purpose=name, **log_fields, window_end_ms=window.end_ms,
            budget_bytes=budget, bytes=wire_size(reply), wanted=len(wanted),
            items=[[i.service, int(i.modality), i.length, i.bits] for i in items],
            controller_ms=round(controller_ms, 3), mantis_ms=round(1000 * mantis_s, 3),
            features_ms=round(1000 * features_s, 3), projector_ms=round(1000 * projector_s, 3),
            quantize_ms=round(1000 * quantize_s, 3),
            encoder_runs={f"{m}/{p}": n for (m, p), n in sorted(self.encoder.runs.items())},
        )
        return reply

    def answer_round(self, request: RoundRequest) -> EvidenceReply | None:
        budget = dict(request.shares).get(self.node)
        now = self.clock.now_ms()
        window = self.buffer.lookup(request.window_end_ms, now) if budget is not None else None
        if window is None:
            self.log.write("round_skipped", round=request.round_id, has_share=budget is not None)
            return None
        return self._reply(Purpose.ROUTINE, request.round_id, window, routine_wanted(window), budget,
                           round=request.round_id)

    def answer_escalation(self, request: EscalationRequest) -> EvidenceReply | None:
        now = self.clock.now_ms()
        window = self.buffer.lookup(request.window_end_ms, now)
        if window is None:
            self.log.write("request_skipped", request=request.request_id)
            return None
        wanted = [(w.service, w.modality) for w in request.items if (w.service, w.modality) in window.cells]
        return self._reply(Purpose.ESCALATION, request.request_id, window, wanted, request.budget_bytes,
                           request=request.request_id)

    async def run(self, host: str, port: int, end_ms: int) -> None:
        reader, writer = await connect(host, port, hello("edge", self.node))

        async def answer(msg) -> None:
            if self.live is not None:
                await self._window_ready(writer, msg.window_end_ms)
            reply = self.answer_round(msg) if isinstance(msg, RoundRequest) else self.answer_escalation(msg)
            if reply is not None:
                frame = encode(reply)
                write_frame(writer, frame)
                await writer.drain()
                self.bytes_sent += len(frame)

        async def serve() -> None:
            answering = []
            while True:
                msg = decode(await read_frame(reader))
                if isinstance(msg, CallerView):
                    self._receive_view(msg)
                elif not isinstance(msg, (RoundRequest, EscalationRequest)):
                    raise ValueError(f"unexpected message {type(msg).__name__}")
                elif self.live is not None:  # waits for caller views, which this loop must keep reading
                    answering = [a for a in answering if not a.done()] + [asyncio.create_task(answer(msg))]
                else:
                    await answer(msg)

        async def tick() -> None:
            de_ms = 1000 * self.check_interval_s
            k = math.ceil(self.window_s / self.check_interval_s)  # first full window
            while (t := k * de_ms) <= end_ms:
                await self.clock.sleep_until(t)
                if self.detector is not None:  # first: an alarm must not wait for the statistics
                    for notice in self.local_check():
                        frame = encode(notice)
                        write_frame(writer, frame)
                        await writer.drain()
                        self.bytes_sent += len(frame)
                if self.live is not None:
                    await self._send_views(writer, self._live_stats())
                k += 1

        tasks = [asyncio.create_task(serve())]
        if self.detector is not None or self.live is not None:
            tasks.append(asyncio.create_task(tick()))
        await self.clock.sleep_until(end_ms)
        for task in tasks:
            error = task.exception() if task.done() else None
            if error is not None:  # the relay outlives every node: a closed link is a failure
                raise RuntimeError(f"edge {self.node} stopped") from error
            task.cancel()
        writer.close()
        self.log.write("stopped", bytes_sent=self.bytes_sent, edge_link_bytes=self.edge_link_bytes,
                       minilm_runs=self.live.severity.encoder_runs if self.live is not None else 0,
                       encoder_runs={f"{m}/{p}": n for (m, p), n in sorted(self.encoder.runs.items())})
