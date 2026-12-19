"""Trained models in the runtime: edge projector and cloud diagnosis.

Edge: `TrainedEncoder.encode` runs the modality projector and the shared nested
projector on one item's features (256 values; the reply sends a prefix).
Cloud: `TrainedDiagnosis` runs fusion + head on the evidence store.
  anomaly   = the most likely class is not "normal" (fault = that class)
  ranking   = active services by root-cause score
  uncertain = verdict healthy but P(anomaly) >= the threshold chosen on
              validation (scripts/select_uncertain.py); a routine round with
              an uncertain verdict starts an escalation
Item age goes to the model in units of Tr (training: 0 fresh, 1 one round old).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from distributed_ofm.protocol import Modality
from distributed_ofm.training.dofm_model import DofmModel

MODALITY_NAMES = {Modality.METRICS: "metric", Modality.LOGS: "log", Modality.TRACES: "trace"}


def load_model(path: Path, threads: int | None = None) -> DofmModel:
    """`threads`: torch threads for this process (runtime: 1; items are encoded one at a time)."""
    if threads:
        torch.set_num_threads(threads)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = DofmModel(ckpt["input_dims"], len(ckpt["fault_types"]), ckpt["fault_types"].index("normal"))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@dataclass
class TrainedEncoder:
    model: DofmModel
    runs: Counter = field(default_factory=Counter)  # (modality, purpose) -> count

    @torch.inference_mode()
    def encode(self, modality: Modality, vector: np.ndarray, purpose: str) -> np.ndarray:
        self.runs[(modality.name.lower(), purpose)] += 1
        return self.model.encode(MODALITY_NAMES[modality], torch.from_numpy(vector)).numpy()


class TrainedDiagnosis:
    def __init__(self, model: DofmModel, services: list[int], num_services: int, routine_interval_s: float,
                 uncertain_threshold: float):
        self.model, self.tr_ms, self.threshold = model, 1000.0 * routine_interval_s, uncertain_threshold
        self.service_mask = torch.zeros(1, num_services, dtype=torch.bool)
        self.service_mask[0, services] = True

    @torch.inference_mode()
    def __call__(self, x: np.ndarray, available: np.ndarray, age_ms: np.ndarray) -> dict:
        if not available.any():
            return {"anomaly": None, "ranking": [], "uncertain": False}
        age = torch.from_numpy(np.maximum(age_ms, 0) / self.tr_ms).float()[None]
        out = self.model.diagnose(torch.from_numpy(x)[None], torch.from_numpy(available)[None], age,
                                  self.service_mask)
        p = torch.softmax(out["system_logits"][0], -1)
        p_anomaly = float(1 - p[self.model.normal_idx])
        anomaly = int(p.argmax()) != self.model.normal_idx
        scores = out["service_logits"][0].masked_fill(~self.service_mask[0], float("-inf"))
        ranking = [int(s) for s in scores.argsort(descending=True) if self.service_mask[0, s]]
        return {"anomaly": anomaly, "fault": int(p.argmax()), "ranking": ranking, "p_anomaly": round(p_anomaly, 4),
                "uncertain": not anomaly and p_anomaly >= self.threshold}


MANTIS = "paris-noah/Mantis-8M"
MANTIS_REVISION = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Only these files are downloaded (deploy/Containerfile, same revisions and patterns) and loaded.
MANTIS_FILES = ["config.json", "model.safetensors"]
MINILM_FILES = ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]
MANTIS_CHUNK = 64  # as in the cached metric embeddings (configs/eadro_stride15.json)


def load_minilm():
    """texts -> L2-normalized MiniLM embeddings (log template severity)."""
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    path = snapshot_download(MINILM, revision=MINILM_REVISION, allow_patterns=MINILM_FILES, local_files_only=True)
    model = SentenceTransformer(path, device="cpu")
    return lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def load_mantis():
    """Raw metric window [T, M] -> metric embedding [256]: Mantis on each z-normalized metric, mean
    over metrics; all-zero metrics get the embedding of zeros (as scripts/encode_metric_windows.py)."""
    from huggingface_hub import snapshot_download
    from mantis.architecture import Mantis8M

    from distributed_ofm.edge.encoders.prompted_mantis import HierarchicalPromptModule, PromptedMantis

    path = snapshot_download(MANTIS, revision=MANTIS_REVISION, allow_patterns=MANTIS_FILES, local_files_only=True)
    net = Mantis8M(device="cpu").from_pretrained(path)
    model = PromptedMantis(net, HierarchicalPromptModule(dim=net.hidden_dim, k_s=0, k_g=0, dropout=0),
                           chunk_size=MANTIS_CHUNK, use_prompts=False, use_checkpoint=False).eval()

    @torch.inference_mode()
    def encode(raw: np.ndarray) -> np.ndarray:
        w = np.asarray(raw, dtype=np.float32).T  # [M, T], float32 arithmetic as data/metric_windows.make_windows
        x = torch.from_numpy(np.ascontiguousarray((w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-6)))
        out = encode.zero.expand(len(x), -1).clone()
        nonzero = x.ne(0).any(1)
        if bool(nonzero.any()):
            out[nonzero] = model(x[nonzero, None, None, :])[:, 0, 0]
        return out.mean(0).numpy()

    with torch.inference_mode():
        encode.zero = model(torch.zeros((1, 1, 1, 60)))[0, 0, 0]
    return encode


def load_threshold(path: Path) -> float:
    return float(json.loads(path.read_text())["uncertain_threshold"])
