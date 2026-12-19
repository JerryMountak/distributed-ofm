"""Trained models in the runtime: edge encoder and cloud diagnosis."""

import numpy as np
import torch

from distributed_ofm.protocol import Modality
from distributed_ofm.runtime.models import TrainedDiagnosis, TrainedEncoder
from distributed_ofm.training.dofm_model import DofmModel

DIMS = {"metric": 6, "log": 5, "trace": 4}


def _model():
    torch.manual_seed(0)
    return DofmModel(DIMS, n_classes=3).eval()


def test_encoder_counts_runs_and_returns_the_full_projection():
    encoder = TrainedEncoder(_model())
    z = encoder.encode(Modality.LOGS, np.ones(5, np.float32), "round")
    assert z.shape == (256,)
    assert encoder.runs == {("logs", "round"): 1}


def test_diagnosis_ranks_only_run_services_and_flags_borderline_healthy():
    model = _model()
    x = np.random.default_rng(0).normal(size=(6, 3, 256)).astype(np.float32)
    available = np.ones((6, 3), bool)
    age = np.zeros((6, 3), np.int64)
    out = TrainedDiagnosis(model, [1, 2, 4], 6, 60, uncertain_threshold=0.0)(x, available, age)
    assert sorted(out["ranking"]) == [1, 2, 4]
    assert out["uncertain"] == (not out["anomaly"])  # threshold 0: every healthy verdict is uncertain
    never = TrainedDiagnosis(model, [1, 2, 4], 6, 60, uncertain_threshold=1.01)(x, available, age)
    assert not never["uncertain"]
    empty = TrainedDiagnosis(model, [1], 6, 60, 0.5)(x, np.zeros((6, 3), bool), age)
    assert empty["anomaly"] is None
