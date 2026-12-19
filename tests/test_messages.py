import numpy as np
import pytest

from distributed_ofm.edge.quantization.spec import QuantSpec
from distributed_ofm.edge.quantization.wire import UniformCodec
from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import (
    AlarmNotice,
    EscalationRequest,
    EvidenceItem,
    EvidenceReply,
    Purpose,
    RoundRequest,
    WantedItem,
    decode,
    encode,
    item_wire_size,
    wire_size,
)

VECTOR = np.random.default_rng(0).standard_normal(256).astype(np.float32)


def _reply():
    items = tuple(
        EvidenceItem.from_vector(VECTOR, service, modality, length, bits)
        for service, modality, length, bits in [
            (0, Modality.METRICS, 256, 32),
            (1, Modality.LOGS, 64, 8),
            (2, Modality.TRACES, 16, 4),
            (3, Modality.METRICS, 8, 2),
            (4, Modality.LOGS, 0, 0),
        ]
    )
    return EvidenceReply(node=2, purpose=Purpose.ESCALATION, ref_id=7, window_end_ms=3_600_000, items=items)


MESSAGES = [
    AlarmNotice(node=1, service=5, window_end_ms=120_000, score=0.75),
    RoundRequest(round_id=3, window_end_ms=180_000, deadline_ms=210_000, shares=((0, 4000), (1, 6000))),
    RoundRequest(round_id=4, window_end_ms=240_000, deadline_ms=270_000, shares=()),
    EscalationRequest(
        request_id=9, node=1, window_end_ms=240_000, deadline_ms=250_000, budget_bytes=20_000,
        items=(WantedItem(5, Modality.TRACES, 0), WantedItem(6, Modality.LOGS, 1)),
    ),
    _reply(),
    EvidenceReply(node=0, purpose=Purpose.ROUTINE, ref_id=3, window_end_ms=180_000, items=()),
]


@pytest.mark.parametrize("msg", MESSAGES, ids=lambda m: type(m).__name__)
def test_round_trip_and_counted_bytes_match_sent_bytes(msg):
    buf = encode(msg)
    assert decode(buf) == msg
    assert wire_size(msg) == len(buf)


def test_item_sizes_include_quantization_info():
    items = _reply().items
    assert [len(i.payload) for i in items] == [1024, 64 + 4, 8 + 4, 2 + 4, 0]
    assert all(item_wire_size(i.length, i.bits) == 6 + len(i.payload) for i in items)


def test_decoded_vectors_match_the_codec():
    raw, q8, q4, q2, absent = decode(encode(_reply())).items
    assert np.array_equal(raw.vector(), VECTOR)
    for item in (q8, q4, q2):
        codec = UniformCodec(QuantSpec(item.bits))
        assert np.array_equal(item.vector(), codec.decode(codec.encode(VECTOR[: item.length])))
    assert absent.vector().size == 0


@pytest.mark.parametrize("length, bits", [(0, 8), (8, 0), (8, 3), (8, 16)])
def test_invalid_items_are_rejected(length, bits):
    with pytest.raises(ValueError):
        EvidenceItem(0, Modality.METRICS, length, bits, b"")


def test_trailing_and_truncated_buffers_are_rejected():
    buf = encode(MESSAGES[0])
    with pytest.raises(ValueError, match="trailing"):
        decode(buf + b"\0")
    with pytest.raises(Exception):
        decode(buf[:-1])
