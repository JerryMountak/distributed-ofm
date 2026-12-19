"""Edge-side telemetry windows and the window buffer.

Windows of this node's services are released on the experiment clock and kept
for the buffer length (long enough for any request: max(Tr, lookback) + W). Each window carries the cached encoder inputs
(replayed when `live_items` is off) and the raw metric window; live items are
computed from raw telemetry by `edge.live_items`. `StubEncoder` stands in for
the projector when no trained model is given (tests).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from distributed_ofm.protocol import Modality

Cell = tuple[int, Modality]  # (service, modality)
CACHE_MODALITIES = (("metric", Modality.METRICS), ("log", Modality.LOGS), ("trace", Modality.TRACES))


@dataclass
class Window:
    end_ms: int
    cells: dict[Cell, np.ndarray]  # encoder inputs
    raw_metrics: dict[int, np.ndarray] = field(default_factory=dict)  # service -> [T, M], local check and Mantis
    bounds: tuple[float, float] = (0.0, 0.0)  # Unix seconds [start, end), for live items


def episode_windows(cache: dict, episode: int, services: list[int], raw: dict | None = None) -> list[Window]:
    """Windows of one episode for the given services; time 0 = first window start.

    A cell is missing when the service is inactive in that window. `raw` is the
    aligned unnormalized metric-window cache used by the local detector.
    """
    rows = (cache["sample_idx"] == episode).nonzero().flatten().tolist()
    if not rows:
        raise ValueError(f"episode {episode} has no windows")
    bounds = cache["window_bounds"]
    start = float(bounds[rows, 0].min())
    widths = [cache["input_dims"][name] for name, _ in CACHE_MODALITIES]
    offsets = np.cumsum([0, *widths])
    if raw is not None and not np.array_equal(raw["window_bounds"].numpy(), bounds.numpy()):
        raise ValueError("raw metric windows are not aligned with the feature cache")
    windows = []
    for row in rows:
        features = cache["embeddings"][row, :, 0].numpy()
        active = cache["service_mask"][row]
        cells = {
            (s, modality): features[s, offsets[i]:offsets[i + 1]].astype(np.float32)
            for s in services if bool(active[s])
            for i, (_, modality) in enumerate(CACHE_MODALITIES)
        }
        metrics = {} if raw is None else {
            s: raw["x"][row, s].numpy().T.astype(np.float32) for s in services if bool(active[s])
        }
        windows.append(Window(round((float(bounds[row, 1]) - start) * 1000), cells, metrics,
                              (float(bounds[row, 0]), float(bounds[row, 1]))))
    return sorted(windows, key=lambda w: w.end_ms)


class WindowBuffer:
    """Releases windows whose end has passed and drops those older than retention."""

    def __init__(self, windows: list[Window], retention_ms: int):
        self._pending = sorted(windows, key=lambda w: w.end_ms)
        self._held: list[Window] = []
        self.retention_ms = retention_ms

    def advance(self, now_ms: int) -> None:
        while self._pending and self._pending[0].end_ms <= now_ms:
            self._held.append(self._pending.pop(0))
        self._held = [w for w in self._held if w.end_ms > now_ms - self.retention_ms]

    def released_after(self, after_ms: int, now_ms: int) -> list[Window]:
        """Held windows ending after `after_ms`, oldest first."""
        self.advance(now_ms)
        return [w for w in self._held if w.end_ms > after_ms]

    def lookup(self, window_end_ms: int, now_ms: int) -> Window | None:
        """Latest held window ending at or before `window_end_ms`."""
        self.advance(now_ms)
        candidates = [w for w in self._held if w.end_ms <= window_end_ms]
        return candidates[-1] if candidates else None


@dataclass
class StubEncoder:
    """Fixed random projection per modality to `out_dim` values; counts runs."""

    input_dims: dict[Modality, int]
    out_dim: int = 256
    seed: int = 0
    runs: Counter = field(default_factory=Counter)  # (modality, purpose) -> count

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self._weights = {
            m: (rng.standard_normal((d, self.out_dim)) / np.sqrt(d)).astype(np.float32)
            for m, d in sorted(self.input_dims.items())
        }

    def encode(self, modality: Modality, vector: np.ndarray, purpose: str) -> np.ndarray:
        self.runs[(modality.name.lower(), purpose)] += 1
        return vector @ self._weights[modality]
