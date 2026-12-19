"""Messages between edge nodes and the cloud, and their exact wire size.

Wire format: little-endian; each message is a 1-byte type tag followed by a
fixed body and its list entries. Every request and reply names its window by
end time, so every node encodes the same interval. Times are experiment-clock milliseconds.

Byte accounting: `wire_size(msg)` is computed from the fields and equals
`len(encode(msg))`, so it includes headers, payload and quantization info
(float16 scale + zero point per quantized item). It EXCLUDES transport
overhead: stream framing and TCP/IP headers added by the deployment.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from distributed_ofm.edge.quantization.spec import SUPPORTED_BITS, QuantSpec
from distributed_ofm.edge.quantization.wire import QuantizedBlock, UniformCodec

RAW_BITS = 32  # full precision: float32 values, no quantization info
ABSENT_BITS = 0  # length 0: the item is not available at the edge


class Modality(IntEnum):
    METRICS = 0
    LOGS = 1
    TRACES = 2


class Purpose(IntEnum):
    ROUTINE = 0
    ESCALATION = 1


class MessageType(IntEnum):
    ALARM_NOTICE = 1
    ROUND_REQUEST = 2
    ESCALATION_REQUEST = 3
    EVIDENCE_REPLY = 4
    CALLER_VIEW = 5


_TAG = struct.Struct("<B")
_ALARM = struct.Struct("<HHQf")  # node, service, window_end_ms, score
_ROUND = struct.Struct("<IQQH")  # round_id, window_end_ms, deadline_ms, n_shares
_SHARE = struct.Struct("<HI")  # node, budget_bytes
_ESCALATION = struct.Struct("<IHQQIH")  # request_id, node, window_end_ms, deadline_ms, budget_bytes, n_items
_WANTED = struct.Struct("<HBB")  # service, modality, priority (0 = highest)
_REPLY = struct.Struct("<HBIQH")  # node, purpose, ref_id, window_end_ms, n_items
_ITEM = struct.Struct("<HBHB")  # service, modality, length, bits
_VIEW = struct.Struct("<HHQH")  # from_node, to_node, window_end_ms, n_callees
_SUMS = struct.Struct("<H7d")  # callee, CALLER_SUMS


def payload_size(length: int, bits: int) -> int:
    """Payload bytes of one item, including quantization info."""
    if bits == ABSENT_BITS:
        return 0
    if bits == RAW_BITS:
        return 4 * length
    return QuantSpec(bits).wire_bytes(length)


def item_wire_size(length: int, bits: int) -> int:
    """Bytes one evidence item adds to a reply; for controller planning."""
    return _ITEM.size + payload_size(length, bits)


@dataclass(frozen=True)
class AlarmNotice:
    """Edge -> cloud, from the local check: which service alarmed, its score and window. No evidence."""

    node: int
    service: int
    window_end_ms: int
    score: float


@dataclass(frozen=True)
class RoundRequest:
    """Cloud -> all edges, routine round: the window, a byte allowance per node and a deadline."""

    round_id: int
    window_end_ms: int
    deadline_ms: int
    shares: tuple[tuple[int, int], ...]  # (node, budget_bytes)


@dataclass(frozen=True)
class WantedItem:
    service: int
    modality: Modality
    priority: int  # cloud root-cause rank, 0 = highest


@dataclass(frozen=True)
class EscalationRequest:
    """Cloud -> one edge, escalation: chosen services/modalities of the latest window."""

    request_id: int
    node: int
    window_end_ms: int
    deadline_ms: int
    budget_bytes: int
    items: tuple[WantedItem, ...]


@dataclass(frozen=True)
class EvidenceItem:
    """One (service, modality) embedding prefix as sent: `length` values at `bits`."""

    service: int
    modality: Modality
    length: int
    bits: int
    payload: bytes = b""

    def __post_init__(self) -> None:
        if self.bits not in (ABSENT_BITS, RAW_BITS, *SUPPORTED_BITS):
            raise ValueError(f"unsupported bits: {self.bits}")
        if (self.length == 0) != (self.bits == ABSENT_BITS):
            raise ValueError("length 0 and bits 0 mark an absent item, and only together")
        if len(self.payload) != payload_size(self.length, self.bits):
            raise ValueError("payload size does not match length and bits")

    @classmethod
    def from_vector(cls, vector, service: int, modality: Modality, length: int, bits: int) -> EvidenceItem:
        """Keep the first `length` values and quantize them to `bits`."""
        if length == 0:
            return cls(service, modality, 0, ABSENT_BITS)
        values = np.asarray(vector, dtype=np.float32)[:length]
        if len(values) != length:
            raise ValueError("length exceeds vector size")
        if bits == RAW_BITS:
            payload = values.astype("<f4").tobytes()
        else:
            payload = UniformCodec(QuantSpec(bits)).encode(values).to_bytes()
        return cls(service, modality, length, bits, payload)

    def vector(self) -> np.ndarray:
        """Dequantized prefix, `length` values."""
        if self.bits == ABSENT_BITS:
            return np.zeros(0, dtype=np.float32)
        if self.bits == RAW_BITS:
            return np.frombuffer(self.payload, dtype="<f4").astype(np.float32)
        spec = QuantSpec(self.bits)
        return UniformCodec(spec).decode(QuantizedBlock.from_bytes(self.payload, spec, self.length))


@dataclass(frozen=True)
class EvidenceReply:
    """Edge -> cloud: items for a round (ref = round_id) or a request (ref = request_id)."""

    node: int
    purpose: Purpose
    ref_id: int
    window_end_ms: int
    items: tuple[EvidenceItem, ...]


@dataclass(frozen=True)
class CallerView:
    """Edge -> edge of the same site (not the uplink): what `from_node`'s services saw when calling
    services hosted on `to_node`, as mergeable sums (edge.features.CALLER_SUMS)."""

    from_node: int
    to_node: int
    window_end_ms: int
    sums: tuple[tuple[int, tuple[float, ...]], ...]  # (callee, 7 sums)


Message = AlarmNotice | RoundRequest | EscalationRequest | EvidenceReply | CallerView


def uplink_class(buf: bytes) -> str:
    """Queue class of an encoded uplink message: alarm, escalation or routine."""
    tag = MessageType(buf[0])
    if tag == MessageType.ALARM_NOTICE:
        return "alarm"
    if tag == MessageType.EVIDENCE_REPLY:
        purpose = Purpose(buf[_TAG.size + 2])  # after the tag and the u16 node
        return "escalation" if purpose == Purpose.ESCALATION else "routine"
    raise ValueError(f"{tag.name} is not an uplink message")


def wire_size(msg: Message) -> int:
    """Encoded size in bytes, computed without encoding."""
    if isinstance(msg, AlarmNotice):
        body = _ALARM.size
    elif isinstance(msg, RoundRequest):
        body = _ROUND.size + _SHARE.size * len(msg.shares)
    elif isinstance(msg, EscalationRequest):
        body = _ESCALATION.size + _WANTED.size * len(msg.items)
    elif isinstance(msg, EvidenceReply):
        body = _REPLY.size + sum(item_wire_size(i.length, i.bits) for i in msg.items)
    elif isinstance(msg, CallerView):
        body = _VIEW.size + _SUMS.size * len(msg.sums)
    else:
        raise TypeError(f"not a message: {type(msg).__name__}")
    return _TAG.size + body


def encode(msg: Message) -> bytes:
    if isinstance(msg, AlarmNotice):
        parts = [_TAG.pack(MessageType.ALARM_NOTICE),
                 _ALARM.pack(msg.node, msg.service, msg.window_end_ms, msg.score)]
    elif isinstance(msg, RoundRequest):
        parts = [_TAG.pack(MessageType.ROUND_REQUEST),
                 _ROUND.pack(msg.round_id, msg.window_end_ms, msg.deadline_ms, len(msg.shares))]
        parts += [_SHARE.pack(node, budget) for node, budget in msg.shares]
    elif isinstance(msg, EscalationRequest):
        parts = [_TAG.pack(MessageType.ESCALATION_REQUEST),
                 _ESCALATION.pack(msg.request_id, msg.node, msg.window_end_ms, msg.deadline_ms,
                                  msg.budget_bytes, len(msg.items))]
        parts += [_WANTED.pack(i.service, i.modality, i.priority) for i in msg.items]
    elif isinstance(msg, EvidenceReply):
        parts = [_TAG.pack(MessageType.EVIDENCE_REPLY),
                 _REPLY.pack(msg.node, msg.purpose, msg.ref_id, msg.window_end_ms, len(msg.items))]
        for i in msg.items:
            parts += [_ITEM.pack(i.service, i.modality, i.length, i.bits), i.payload]
    elif isinstance(msg, CallerView):
        parts = [_TAG.pack(MessageType.CALLER_VIEW),
                 _VIEW.pack(msg.from_node, msg.to_node, msg.window_end_ms, len(msg.sums))]
        parts += [_SUMS.pack(callee, *sums) for callee, sums in msg.sums]
    else:
        raise TypeError(f"not a message: {type(msg).__name__}")
    return b"".join(parts)


def decode(buf: bytes) -> Message:
    view = memoryview(buf)
    (tag,), offset = _TAG.unpack_from(view), _TAG.size

    def take(fmt: struct.Struct) -> tuple:
        nonlocal offset
        values = fmt.unpack_from(view, offset)
        offset += fmt.size
        return values

    tag = MessageType(tag)
    if tag == MessageType.ALARM_NOTICE:
        msg: Message = AlarmNotice(*take(_ALARM))
    elif tag == MessageType.ROUND_REQUEST:
        round_id, window_end, deadline, n = take(_ROUND)
        msg = RoundRequest(round_id, window_end, deadline, tuple(take(_SHARE) for _ in range(n)))
    elif tag == MessageType.ESCALATION_REQUEST:
        *head, n = take(_ESCALATION)
        wanted = []
        for _ in range(n):
            service, modality, priority = take(_WANTED)
            wanted.append(WantedItem(service, Modality(modality), priority))
        msg = EscalationRequest(*head, tuple(wanted))
    elif tag == MessageType.CALLER_VIEW:
        *head, n = take(_VIEW)
        sums = []
        for _ in range(n):
            callee, *values = take(_SUMS)
            sums.append((callee, tuple(values)))
        msg = CallerView(*head, tuple(sums))
    else:
        node, purpose, ref_id, window_end, n = take(_REPLY)
        items = []
        for _ in range(n):
            service, modality, length, bits = take(_ITEM)
            size = payload_size(length, bits)
            items.append(EvidenceItem(service, Modality(modality), length, bits,
                                      bytes(view[offset:offset + size])))
            offset += size
        msg = EvidenceReply(node, Purpose(purpose), ref_id, window_end, tuple(items))
    if offset != len(buf):
        raise ValueError(f"{len(buf) - offset} trailing bytes after {tag.name}")
    return msg
