from __future__ import annotations

from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FEATURE_CACHE = PROJECT_ROOT / "data" / "features" / "features_eadro_per_service.pt"
LABEL_CACHE = PROJECT_ROOT / "data" / "features" / "eadro_raw_ws60_s60.pt"


def load_experiment_data(feature_cache: Path, label_cache: Path) -> dict:
    """Load aligned per-service features and canonical EADRO task labels."""
    for path, description in (
        (feature_cache, "per-service feature"),
        (label_cache, "raw-window label"),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required {description} cache not found: {path}. "
                "Build a features.pt cache with features shaped (N, S, M, D) "
                "and the matching raw_windows.pt label cache."
            )

    feature_payload = torch.load(feature_cache, map_location="cpu", weights_only=False)
    label_payload = torch.load(label_cache, map_location="cpu", weights_only=False)
    features = feature_payload.get("features")
    raw_windows = label_payload.get("x")
    anomaly_type = label_payload.get("anomaly_type")
    root_cause_service = label_payload.get("root_cause_service")
    sample_idx = label_payload.get("sample_idx")
    fault_types = label_payload.get("fault_types")

    if not torch.is_tensor(features) or features.ndim != 4:
        raise ValueError(f"{feature_cache} must contain features with shape (N, S, M, D)")
    if not torch.is_tensor(raw_windows) or raw_windows.ndim != 4:
        raise ValueError(f"{label_cache} must contain x with shape (N, S, M, T)")

    n_rows, n_services = features.shape[:2]
    if features.shape[:3] != raw_windows.shape[:3]:
        raise ValueError(
            f"feature cache shape {tuple(features.shape)} does not align with raw windows "
            f"{tuple(raw_windows.shape)} on (N, S, M)"
        )
    if not all(torch.is_tensor(value) for value in (anomaly_type, root_cause_service, sample_idx)):
        raise ValueError(f"{label_cache} must contain tensor labels and sample_idx")
    if anomaly_type.shape != (n_rows,) or root_cause_service.shape != (n_rows,) or sample_idx.shape != (n_rows,):
        raise ValueError("cached anomaly_type, root_cause_service, and sample_idx must match feature rows")
    if "anomaly_type" in feature_payload and not torch.equal(feature_payload["anomaly_type"].cpu(), anomaly_type.cpu()):
        raise ValueError("feature and label caches disagree on anomaly_type; rebuild the stale cache")
    if "sample_idx" in feature_payload and not torch.equal(feature_payload["sample_idx"].cpu(), sample_idx.cpu()):
        raise ValueError("feature and label caches disagree on sample_idx; rebuild the stale cache")
    if not isinstance(fault_types, list) or "normal" not in fault_types:
        raise ValueError(f"{label_cache} must contain fault_types including 'normal'")
    if bool(((anomaly_type < 0) | (anomaly_type >= len(fault_types))).any()):
        raise ValueError("anomaly_type contains class indices outside fault_types")

    service_mask = label_payload.get("service_mask")
    if service_mask is None:
        service_mask = raw_windows.abs().sum(dim=(-1, -2)) > 0
    if not torch.is_tensor(service_mask) or service_mask.shape != (
        n_rows,
        n_services,
    ):
        raise ValueError(f"service_mask must have shape {(n_rows, n_services)}")

    service_mask = service_mask.bool()
    valid_rca = root_cause_service >= 0
    if not bool(valid_rca.any()):
        raise ValueError("root_cause_service has no labeled rows; RCA training requires at least one target")
    if bool((root_cause_service[valid_rca] >= n_services).any()):
        raise ValueError(f"root_cause_service labels must be less than the service count {n_services}")
    if bool((~service_mask[valid_rca, root_cause_service[valid_rca]]).any()):
        raise ValueError("root_cause_service refers to an inactive service; check cache alignment")

    return {
        "features": features.float(),
        "anomaly_type": anomaly_type.long(),
        "root_cause_service": root_cause_service.long(),
        "service_mask": service_mask,
        "sample_idx": sample_idx.cpu().numpy(),
        "fault_types": fault_types,
        "feature_cache": str(feature_cache),
        "label_cache": str(label_cache),
    }
