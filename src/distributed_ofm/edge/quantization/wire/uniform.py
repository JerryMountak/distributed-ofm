"""Pure array math for per-vector uniform quantization."""

from __future__ import annotations

import numpy as np

from ..spec import MIN_SCALE, QuantSpec


def compute_params(x: np.ndarray, spec: QuantSpec) -> tuple[np.ndarray, np.ndarray | None]:
    """Per-vector (scale, zero_point), both float16 with shape x.shape[:-1]."""
    x = np.asarray(x, dtype=np.float32)
    
    if spec.symmetric:
        scale = np.abs(x).max(axis=-1) / spec.qmax
        return np.maximum(scale, MIN_SCALE).astype(np.float16), None
    
    lo, hi = x.min(axis=-1), x.max(axis=-1)
    scale = (hi - lo) / (spec.levels - 1)
    
    return np.maximum(scale, MIN_SCALE).astype(np.float16), lo.astype(np.float16)


def quantize(x: np.ndarray, scale: np.ndarray, zero_point: np.ndarray | None, spec: QuantSpec) -> np.ndarray:
    """float [..., d] -> uint8 codes [..., d] in [0, levels-1]."""
    x = np.asarray(x, dtype=np.float32)
    s = scale.astype(np.float32)[..., None]
    
    if spec.symmetric:
        q = np.clip(np.rint(x / s), -spec.qmax, spec.qmax) + spec.qmax
    else:
        z = zero_point.astype(np.float32)[..., None]
        q = np.clip(np.rint((x - z) / s), 0, spec.levels - 1)
    
    return q.astype(np.uint8)


def dequantize(codes: np.ndarray, scale: np.ndarray, zero_point: np.ndarray | None, spec: QuantSpec) -> np.ndarray:
    """uint8 codes [..., d] -> float32 [..., d]."""
    s = scale.astype(np.float32)[..., None]
    c = codes.astype(np.float32)
    
    if spec.symmetric:
        return (c - spec.qmax) * s
    
    return c * s + zero_point.astype(np.float32)[..., None]
