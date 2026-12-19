"""Edge log/trace items, edge projector transmission and cloud masking."""

import numpy as np
import torch

from distributed_ofm.edge.data.schemas import Span, Trace
from distributed_ofm.edge.features import (
    FAILURE_PHRASES, TemplateSeverity, callee_stats, deviation, drop_inactive, log_stats, trace_stats,
)
from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import EvidenceItem
from distributed_ofm.training.dofm_model import DofmModel, transmit

DIMS = {"metric": 6, "log": 5, "trace": 4}


def test_edge_self_latency_subtracts_only_same_service_children():
    spans = [Span("a", None, "front", 0, 100_000), Span("b", "a", "front", 1, 20_000),
             Span("c", "a", "back", 2, 50_000)]
    stats = trace_stats([Trace("t", spans)], [(0.0, 1.0)])
    spans_, self_mean, self_max = stats["front"][0, :3]
    assert (spans_, self_max) == (2, 80.0)  # 100 - 20 ms: the remote child is not visible to front's node
    assert self_mean == 50.0  # (80 + 20) / 2
    assert stats["back"][0, 2] == 50.0


def test_transmit_matches_the_wire_codec():
    torch.manual_seed(0)
    z = torch.randn(3, 2, 256)
    length = torch.tensor([[8, 256], [64, 16], [32, 128]])
    bits = torch.tensor([[2, 32], [8, 4], [4, 2]])
    sent = transmit(z, length, bits)
    for i in range(3):
        for j in range(2):
            n, b = int(length[i, j]), int(bits[i, j])
            wire = EvidenceItem.from_vector(z[i, j].numpy(), 0, Modality.LOGS, n, b).vector()
            assert np.allclose(sent[i, j, :n].numpy(), wire, atol=1e-6)
            assert not sent[i, j, n:].any()


def test_absent_items_do_not_change_the_diagnosis():
    torch.manual_seed(0)
    model = DofmModel(DIMS, n_classes=3).eval()
    z = torch.randn(1, 4, 3, 256)
    available = torch.ones(1, 4, 3, dtype=torch.bool)
    available[0, 1, 2] = False
    age = torch.zeros(1, 4, 3)
    mask = torch.ones(1, 4, dtype=torch.bool)
    out = model.diagnose(z, available, age, mask)
    z2 = z.clone()
    z2[0, 1, 2] = 100.0  # garbage in an absent slot
    out2 = model.diagnose(z2, available, age, mask)
    assert torch.allclose(out["system_logits"], out2["system_logits"])
    assert torch.allclose(out["service_logits"], out2["service_logits"])
    assert model.encode_all(torch.randn(2, 4, sum(DIMS.values()))).shape == (2, 4, 3, 256)


def test_deviation_is_causal_and_needs_a_baseline():
    ends = np.arange(1, 41) * 15.0
    x = np.tile(np.array([[10.0, 1.0]]), (40, 1)) + np.random.default_rng(0).normal(0, 0.5, (40, 2))
    item = deviation(ends, x)
    assert item.shape == (40, 8)
    assert not item[:6].any()  # fewer than 3 windows end at least 60 s earlier
    assert item[6, 4:].all()  # all four z values present -> all flags set
    spiked = x.copy()
    spiked[-1, 0] = 1000.0
    after = deviation(ends, spiked)
    assert np.array_equal(after[:-1], item[:-1])  # the past does not see the future
    assert after[-1, 0] > item[-1, 0] and after[-1, 2] > item[-1, 2]


def test_inactive_service_has_no_item():
    ends = np.arange(1, 201) * 15.0
    x = np.zeros((200, 1))
    x[:5] = 1.0  # active only at the start, then silent for longer than the 30 min baseline
    kept = drop_inactive(ends, x, x[:, 0])
    assert np.isfinite(kept[:100]).all() and np.isnan(kept[-50:]).all()


def test_client_spans_describe_the_called_service():
    spans = [Span("root", None, "front", 0, 100_000, kind="server"),
             Span("call", "root", "front", 1_000, 80_000, kind="client", peer="back"),
             Span("srv", "call", "back", 5_000, 50_000, kind="server")]
    stats = callee_stats([Trace("t", spans)], [(0.0, 1.0)])
    assert set(stats) == {"back"}
    calls, latency_mean, latency_max, gap_mean, gap_max, errors = stats["back"][0]
    assert (calls, latency_mean, gap_mean, errors) == (1, 80.0, 30.0, 0)


def test_severity_runs_the_encoder_once_per_template():
    calls = []

    def embed(texts):
        calls.append(list(texts))
        v = np.array([[1.0, 0.0] if "fail" in t or t in FAILURE_PHRASES else [0.0, 1.0] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    severity = TemplateSeverity(embed)
    lines = ["request failed", "ok", "ok"]
    first = log_stats(lines, lines, severity)
    log_stats(lines, lines, severity)
    assert calls[1:] == [["ok", "request failed"]]  # after the anchors, each template once
    assert list(first) == [3, 1, 2, 1.0, 1 / 3]
