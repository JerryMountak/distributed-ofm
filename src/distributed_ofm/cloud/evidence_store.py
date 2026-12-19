"""Cloud evidence store: latest item per (service, modality).

Assembly returns the fusion input with an availability mask and per-item
ages, so the diagnosis can reuse older items (or mask them).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import EvidenceReply

MODALITIES = (Modality.METRICS, Modality.LOGS, Modality.TRACES)


@dataclass(frozen=True)
class StoredItem:
    window_end_ms: int
    length: int
    bits: int
    vector: np.ndarray  # dequantized prefix


class EvidenceStore:
    def __init__(self, num_services: int, dim: int):
        self.num_services, self.dim = num_services, dim
        self.items: dict[tuple[int, Modality], StoredItem] = {}

    def put(self, reply: EvidenceReply) -> None:
        for item in reply.items:
            key = (item.service, item.modality)
            old = self.items.get(key)
            if item.length and (old is None or reply.window_end_ms >= old.window_end_ms):
                self.items[key] = StoredItem(reply.window_end_ms, item.length, item.bits, item.vector())

    def assemble(self, now_ms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x [S, M, dim] zero-padded prefixes, available [S, M], age_ms [S, M] (-1 if missing)."""
        x = np.zeros((self.num_services, len(MODALITIES), self.dim), np.float32)
        available = np.zeros((self.num_services, len(MODALITIES)), bool)
        age = np.full((self.num_services, len(MODALITIES)), -1, np.int64)
        for (service, modality), stored in self.items.items():
            m = MODALITIES.index(modality)
            x[service, m, : stored.length] = stored.vector
            available[service, m] = True
            age[service, m] = now_ms - stored.window_end_ms
        return x, available, age
