import pytest
import torch

from distributed_ofm.data.metric_windows import (
    detector_windows, label_windows, make_windows, metric_arrays,
)
from distributed_ofm.edge.data.schemas import FaultEvent, MetricSeries
from scripts.encode_metric_windows import encode_batch


def _metrics():
    return [
        MetricSeries(
            name=f"metric_{index}",
            points=[(float(tick), float(tick * (index + 1))) for tick in range(10)],
            metadata={"service": "service"},
        )
        for index in range(7)
    ]


def test_rejects_missing_metric_samples():
    metrics = _metrics()
    metrics[1].points.pop(3)
    with pytest.raises(ValueError, match="unaligned"):
        metric_arrays(metrics, {"service": 0})


def test_detector_receives_original_scale_for_overlapping_windows():
    timestamps, values = metric_arrays(_metrics(), {"service": 0})
    normalized, bounds = make_windows(timestamps, values, size=4, stride=2)
    detector = detector_windows(timestamps, values, bounds)
    assert detector[1, 0, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert not torch.equal(detector, normalized)


def test_overlapping_fault_labels_are_chronological():
    events = [
        FaultEvent("later", "other", "network_loss", 5, 8),
        FaultEvent("earlier", "service", "cpu_load", 1, 4),
    ]
    labels, roots = label_windows(
        torch.tensor([[2.0, 6.0], [4.0, 6.0], [8.0, 9.0]]),
        events,
        {"service": 0, "other": 1},
        ["normal", "cpu_load", "network"],
    )
    assert labels.tolist() == [1, 2, 0]
    assert roots.tolist() == [0, 1, -1]


def test_encoding_reuses_zero_channel_without_changing_mean():
    class Model:
        def __call__(self, value):
            return torch.stack((value.sum(-1), value.mean(-1)), dim=-1)

    model = Model()
    windows = torch.tensor([[[[0.0, 0.0], [1.0, 3.0]]]])
    zero = model(torch.zeros(1, 1, 1, 2))[0, 0, 0]
    actual = encode_batch(model, windows, zero)
    expected = model(windows).mean(dim=2)
    assert torch.equal(actual, expected)
