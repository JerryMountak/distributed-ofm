"""QuantizedBlock: what actually goes on the wire for a batch of quantized vectors."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..spec import QuantSpec


@dataclass(frozen=True)
class QuantizedBlock:
    spec: QuantSpec
    dim: int  # number of entries per vector (the prefix length)
    payload: np.ndarray  # uint8   [..., payload_bytes]
    scale: np.ndarray  # float16 [...]
    zero_point: np.ndarray | None  # float16 [...] (None for symmetric)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return tuple(self.scale.shape)

    @property
    def num_vectors(self) -> int:
        return math.prod(self.batch_shape)

    @property
    def nbytes(self) -> int:
        """Honest wire size (payload + side-info), excluding message headers."""
        return self.num_vectors * self.spec.wire_bytes(self.dim)

    # --- serialization: per vector [scale f16][zero f16]?[packed codes], little-endian ---
    def to_bytes(self) -> bytes:
        side = [self.scale] + ([] if self.zero_point is None else [self.zero_point])
        side = np.ascontiguousarray(np.stack(side, axis=-1).astype("<f2"))
        side_b = side.view(np.uint8).reshape(*self.batch_shape, -1)
        return np.concatenate([side_b, self.payload], axis=-1).tobytes()

    @classmethod
    def from_bytes(cls, buf: bytes, spec: QuantSpec, dim: int, batch_shape: tuple[int, ...] = ()) -> QuantizedBlock:
        rec = spec.wire_bytes(dim)
        if len(buf) != math.prod(batch_shape) * rec:
            raise ValueError(f"expected {math.prod(batch_shape) * rec} bytes, got {len(buf)}")
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(*batch_shape, rec)
        side = np.ascontiguousarray(arr[..., : spec.side_info_bytes]).view("<f2")
        side = side.reshape(*batch_shape, -1).astype(np.float16)
        return cls(
            spec=spec,
            dim=dim,
            payload=arr[..., spec.side_info_bytes :].copy(),
            scale=side[..., 0],
            zero_point=None if spec.symmetric else side[..., 1],
        )
