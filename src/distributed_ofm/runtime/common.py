"""Transport framing, experiment clock and event log shared by all processes.

Framing: each frame is a 4-byte little-endian length followed by the frame
bytes. Frames carry either a protocol message (`protocol.messages`) or a
one-time hello naming the peer, which the relay echoes. The 4-byte length is transport overhead and
is not part of the counted message bytes.
"""

from __future__ import annotations

import asyncio
import json
import struct
import time
from pathlib import Path

_LENGTH = struct.Struct("<I")
_HELLO = struct.Struct("<5sH")  # role ("edge" or "cloud"), node id


async def read_frame(reader: asyncio.StreamReader) -> bytes:
    (length,) = _LENGTH.unpack(await reader.readexactly(_LENGTH.size))
    return await reader.readexactly(length)


async def connect(host: str, port: int, greeting: bytes, timeout_s: float = 30.0):
    """Open a connection to the relay and send the hello; retry until the relay echoes it.

    Processes start together, so the relay may not listen yet; an ssh tunnel or a
    container port in front of it accepts the connection and then closes it.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            reader, writer = await asyncio.open_connection(host, port)
            write_frame(writer, greeting)
            await writer.drain()
            if await asyncio.wait_for(read_frame(reader), 5.0) == greeting:
                return reader, writer
            raise ConnectionError("relay sent no hello echo")
        except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError):
            if time.monotonic() > deadline:
                raise
            await asyncio.sleep(0.2)


def write_frame(writer: asyncio.StreamWriter, payload: bytes) -> None:
    writer.write(_LENGTH.pack(len(payload)) + payload)


def hello(role: str, node: int = 0) -> bytes:
    return _HELLO.pack(role.encode(), node)


def parse_hello(frame: bytes) -> tuple[str, int]:
    role, node = _HELLO.unpack(frame)
    return role.rstrip(b"\0").decode(), node


class Clock:
    """Experiment clock: milliseconds since the run start `t0` (Unix seconds)."""

    def __init__(self, t0: float):
        self.t0 = t0

    def now_ms(self) -> int:
        return int((time.time() - self.t0) * 1000)

    async def sleep_until(self, t_ms: float) -> None:
        delay = self.t0 + t_ms / 1000 - time.time()
        if delay > 0:
            await asyncio.sleep(delay)


class EventLog:
    """Append-only JSONL log; every event carries the process and experiment time."""

    def __init__(self, path: Path, process: str, clock: Clock):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self.process, self.clock = process, clock

    def write(self, event: str, **fields) -> None:
        record = {"t_ms": self.clock.now_ms(), "process": self.process, "event": event, **fields}
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()
