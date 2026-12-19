"""Quantization spec: the single source of truth for bit-width, scheme and wire sizes."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_BITS = (2, 4, 8)  # must divide 8 so codes pack without straddling bytes
SCALE_BYTES = 2  # scale / zero-point are transmitted as float16
MIN_SCALE = 1e-6  # floor for constant vectors; still representable in float16


@dataclass(frozen=True)
class QuantSpec:
    """Per-vector uniform quantization.

    symmetric=False: affine min/max, 2^bits levels, side-info = scale + zero-point (4 B).
    symmetric=True : zero-centred, 2^bits - 1 levels, side-info = scale only (2 B).
    """

    bits: int = 8
    symmetric: bool = False

    def __post_init__(self) -> None:
        if self.bits not in SUPPORTED_BITS:
            raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {self.bits}")

    @property
    def levels(self) -> int:
        return 1 << self.bits

    @property
    def qmax(self) -> int:
        """Largest positive code in the symmetric scheme."""
        return (1 << (self.bits - 1)) - 1

    @property
    def side_info_bytes(self) -> int:
        return SCALE_BYTES * (1 if self.symmetric else 2)

    def payload_bytes(self, dim: int) -> int:
        return -(-dim * self.bits // 8)

    def wire_bytes(self, dim: int) -> int:
        """Bytes for ONE quantized vector of `dim` entries (payload + side-info).

        Excludes message headers (item id, bits, dim, ...): those belong to the
        Item/Packet schema.
        """
        return self.payload_bytes(dim) + self.side_info_bytes
