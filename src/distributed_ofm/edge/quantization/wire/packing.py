"""Lossless bit-packing of small unsigned integer codes into bytes."""

from __future__ import annotations

import numpy as np

from ..spec import SUPPORTED_BITS


def _check_bits(bits: int) -> None:
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits}")


def pack(codes: np.ndarray, bits: int) -> np.ndarray:
    """uint8 codes [..., d] (values < 2**bits) -> uint8 [..., ceil(d*bits/8)]."""
    _check_bits(bits)
    codes = np.asarray(codes, dtype=np.uint8)
    if bits == 8:
        return codes.copy()
    
    per = 8 // bits
    pad = (-codes.shape[-1]) % per
    if pad:
        codes = np.pad(codes, [(0, 0)] * (codes.ndim - 1) + [(0, pad)])
    
    grouped = codes.reshape(*codes.shape[:-1], -1, per)
    shifts = (np.arange(per) * bits).astype(np.uint8)
    
    return np.bitwise_or.reduce(grouped << shifts, axis=-1).astype(np.uint8)


def unpack(packed: np.ndarray, bits: int, dim: int) -> np.ndarray:
    """Inverse of `pack`: uint8 [..., nbytes] -> uint8 codes [..., dim]."""
    _check_bits(bits)
    packed = np.asarray(packed, dtype=np.uint8)
    expected = -(-dim * bits // 8)
    if packed.shape[-1] != expected:
        raise ValueError(f"expected {expected} packed bytes for dim={dim}, got {packed.shape[-1]}")
    
    if bits == 8:
        return packed.copy()
    
    per = 8 // bits
    shifts = (np.arange(per) * bits).astype(np.uint8)
    mask = np.uint8((1 << bits) - 1)
    codes = (packed[..., None] >> shifts) & mask
    
    return codes.reshape(*packed.shape[:-1], -1)[..., :dim].astype(np.uint8)
