from types import SimpleNamespace

import numpy as np
import pytest

from distributed_ofm.edge.detector import (
    AlarmConfig,
    AlarmLayer,
    FeatureConfig,
    MetricDetector,
    ServiceSequence,
    alarm_sequence,
    calibrate_thresholds,
)
from distributed_ofm.edge.detector_training.data import scoped_labels


def _synthetic(seed=0, n=40, fault=(25, 28)):
    rng = np.random.default_rng(seed)
    windows = rng.normal(1.0, 0.1, size=(n, 12, 7))
    labels = np.zeros(n, dtype=np.int64)
    windows[fault[0] : fault[1], :, :3] += 3.0
    labels[fault[0] : fault[1]] = 1
    return windows, labels


def test_streaming_matches_batch_scores():
    detector = MetricDetector(n_estimators=10, max_depth=4)
    seqs = [ServiceSequence(s, *_synthetic(i)) for i, s in enumerate(["a", "b"])]
    detector.fit(seqs)
    detector.configure_alarm(AlarmConfig(), {"a": (0.5, 0.25), "b": (0.5, 0.25)})
    batch = {s.service: detector.score_sequence(s) for s in seqs}
    detector.reset()
    for tick in range(len(seqs[0].windows)):
        out = detector.step(tick, {s.service: s.windows[tick] for s in seqs})
        for s in seqs:
            assert out.suspicion[s.service] == pytest.approx(batch[s.service][tick])


def test_fit_ignores_dropped_windows_and_detects_fault():
    windows, labels = _synthetic()
    keep = np.ones(len(labels), bool)
    keep[30:35] = False  # dropped windows must not need a label
    seq = ServiceSequence("a", windows, labels, keep)
    detector = MetricDetector(n_estimators=10, max_depth=4).fit([seq])
    scores = detector.score_sequence(seq)
    assert scores[25:28].min() > 0.5 > scores[:20].max()


def test_rolling_features_are_causal():
    detector = MetricDetector(n_estimators=5, max_depth=3, features=FeatureConfig(mode="rolling"))
    windows, labels = _synthetic()
    seq = ServiceSequence("a", windows, labels)
    detector.fit([seq])
    changed = windows.copy()
    changed[30:] += 5.0
    later = detector.score_sequence(ServiceSequence("a", changed, labels))
    assert np.allclose(later[:30], detector.score_sequence(seq)[:30])


def test_calibrated_thresholds_respect_floors_and_pooled_fallback():
    zeros = np.zeros(60)
    config = AlarmConfig()
    thresholds = calibrate_thresholds(
        [("a", zeros, np.ones(60, bool)), ("rare", zeros[:5], np.ones(5, bool))], config
    )
    assert thresholds["a"] == (config.hi_floor, config.lo_floor)
    assert thresholds["rare"] == thresholds["a"]


def test_alarm_layer_k_of_n_raise_and_clear_matches_array_replay():
    config = AlarmConfig(k=2, n=3, alpha=1.0)
    thresholds = (0.6, 0.3)
    scores = np.array([0.0, 0.7, 0.0, 0.7, 0.8, 0.5, 0.2, 0.1, 0.9, 0.0])
    firing, rose = alarm_sequence(scores, thresholds, config)
    assert rose.tolist() == [False, False, False, True, False, False, False, False, False, False]
    assert firing.tolist()[3:7] == [True, True, True, False]
    layer = AlarmLayer(config, {"a": thresholds})
    for tick, value in enumerate(scores):
        out = layer.step(tick, {"a": float(value)})
        assert ("a" in out.firing) == bool(firing[tick])
        assert ("a" in out.fired_now) == bool(rose[tick])


def test_alarm_layer_requires_calibration():
    with pytest.raises(RuntimeError):
        AlarmLayer(AlarmConfig()).step(0, {"a": 0.5})


def test_scoped_labels_drop_out_of_scope_and_neighbours():
    n = 12
    starts = np.arange(n) * 60
    fault = lambda kind, a, b: SimpleNamespace(
        service="a", fault_type=kind, start_ts=a * 60, end_ts=b * 60
    )
    episode = SimpleNamespace(
        starts=starts,
        ends=starts + 60,
        windows={"a": np.zeros((n, 60, 7))},
        faults=[fault("cpu_load", 1, 3), fault("network_delay", 6, 8)],
    )
    result = scoped_labels(episode, {"cpu_load"})
    assert result.labels["a"].tolist() == [0, 1, 1] + [0] * 9
    assert result.keep["a"].tolist() == [True] * 5 + [False] * 4 + [True] * 3
