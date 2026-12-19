"""Public edge/cloud API: encode a (prefix-truncated) vector, decode it back."""

from __future__ import annotations

import numpy as np

from . import packing, uniform
from .block import QuantizedBlock
from ..spec import QuantSpec


class UniformCodec:
    def __init__(self, spec: QuantSpec):
        self.spec = spec

    def wire_bytes(self, dim: int) -> int:
        return self.spec.wire_bytes(dim)

    def encode(self, x: np.ndarray) -> QuantizedBlock:
        """x: float [..., d] -> QuantizedBlock."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim < 1 or x.shape[-1] < 1:
            raise ValueError("x must have a non-empty last axis")
        
        scale, zp = uniform.compute_params(x, self.spec)
        codes = uniform.quantize(x, scale, zp, self.spec)
        
        return QuantizedBlock(
            spec=self.spec,
            dim=x.shape[-1],
            payload=packing.pack(codes, self.spec.bits),
            scale=scale,
            zero_point=zp,
        )

    def decode(self, block: QuantizedBlock) -> np.ndarray:
        """QuantizedBlock -> float32 [..., d]."""
        if block.spec != self.spec:
            raise ValueError(f"block spec {block.spec} != codec spec {self.spec}")
        
        codes = packing.unpack(block.payload, self.spec.bits, block.dim)
        
        return uniform.dequantize(codes, block.scale, block.zero_point, self.spec)
