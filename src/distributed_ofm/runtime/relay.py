"""Shared uplink: one relay between all edge nodes and the cloud.

Uplink frames from every edge share one capacity profile (the SUM of edge
traffic is limited, including the drop at t_c). Frames wait in one queue per
class, served in the configured order (alarms, then escalation, then routine), FIFO within a class; a frame in
transmission is not preempted. Shaping counts message bytes, not the 4-byte
framing. Downlink requests are routed unshaped: round requests to every edge,
escalation requests to the named node. Caller views (live edge items) go from edge to edge over the edge site's network, also unshaped and not
part of the uplink.
"""

from __future__ import annotations

import asyncio
from collections import deque

from distributed_ofm.config import BudgetProfile
from distributed_ofm.protocol.messages import (
    CallerView, EscalationRequest, MessageType, RoundRequest, decode, uplink_class,
)
from distributed_ofm.runtime.common import Clock, EventLog, parse_hello, read_frame, write_frame


class Relay:
    def __init__(self, budget: BudgetProfile, queue_order: tuple[str, ...], clock: Clock, log: EventLog):
        self.budget, self.clock, self.log = budget, clock, log
        self.queues: dict[str, deque] = {name: deque() for name in queue_order}
        self.edges: dict[int, asyncio.StreamWriter] = {}
        self.cloud: asyncio.StreamWriter | None = None
        self._ready = asyncio.Event()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        greeting = await read_frame(reader)
        role, node = parse_hello(greeting)
        write_frame(writer, greeting)  # tells the client it reached the relay (common.connect)
        await writer.drain()
        if role == "cloud":
            self.cloud = writer
        else:
            self.edges[node] = writer
        self.log.write("connected", role=role, node=node)
        try:
            while True:
                frame = await read_frame(reader)
                if role == "cloud":
                    await self._downlink(frame)
                elif frame[0] == MessageType.CALLER_VIEW:
                    await self._edge_link(frame)
                else:
                    self.queues[uplink_class(frame)].append((node, frame, self.clock.now_ms()))
                    self._ready.set()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass

    async def _downlink(self, frame: bytes) -> None:
        msg = decode(frame)
        if isinstance(msg, RoundRequest):
            targets = list(self.edges.items())
        elif isinstance(msg, EscalationRequest):
            targets = [(msg.node, self.edges[msg.node])]
        else:
            raise TypeError(f"unexpected downlink message {type(msg).__name__}")
        for node, writer in targets:
            write_frame(writer, frame)
            await writer.drain()
        self.log.write("downlink", kind=type(msg).__name__, nodes=[n for n, _ in targets], bytes=len(frame))

    async def _edge_link(self, frame: bytes) -> None:
        msg: CallerView = decode(frame)
        write_frame(self.edges[msg.to_node], frame)
        await self.edges[msg.to_node].drain()
        self.log.write("edge_link", from_node=msg.from_node, to_node=msg.to_node,
                       window_end_ms=msg.window_end_ms, bytes=len(frame))

    def _next(self):
        for name, queue in self.queues.items():
            if queue:
                return name, queue.popleft()
        return None

    async def send_loop(self) -> None:
        """Serialize queued uplink frames at the profile rate and forward them."""
        while True:
            entry = self._next()
            if entry is None:
                self._ready.clear()
                await self._ready.wait()
                continue
            name, (node, frame, enqueued_ms) = entry
            start_ms = self.clock.now_ms()
            end_ms = 1000 * self.budget.finish_time(start_ms / 1000, len(frame))
            await self.clock.sleep_until(end_ms)
            write_frame(self.cloud, frame)
            await self.cloud.drain()
            self.log.write("uplink", node=node, kind=name, bytes=len(frame),
                           enqueued_ms=enqueued_ms, start_ms=start_ms, end_ms=round(end_ms))


async def run_relay(relay: Relay, host: str, port: int, end_ms: int, started: asyncio.Event | None = None) -> None:
    server = await asyncio.start_server(relay.handle, host, port)
    relay.port = server.sockets[0].getsockname()[1]
    if started is not None:
        started.set()
    sender = asyncio.create_task(relay.send_loop())
    try:
        await relay.clock.sleep_until(end_ms)
    finally:
        sender.cancel()
        server.close()
