"""Live edge items from raw telemetry.

At every window end the node computes, for each local service, the log
statistics (templates; MiniLM once per new template) and the service's own
span statistics; for each called service it computes the caller view of its
local services' client spans as mergeable sums. Views of services on other
nodes are sent to those nodes over the edge site's network; a window is
complete when every node's view has arrived (`complete`, then `close`).
Windows are keyed by their end on the experiment clock (ms), as in messages.

Items are built on request: logs and traces as z-scores against the service's
own history (`features.deviation`), metrics with Mantis on the z-normalized
raw window. History: 60 min of statistics per service (30 min of baselines,
each checked for activity over the 30 min before it), a few KB, kept apart from the window buffer.

Static roles come from `prepare`: `called` = services that any client span of
the episode calls (otherwise the caller view is "not observed", as in the
training cache).
"""

from __future__ import annotations

import bisect
from collections.abc import Callable
from pathlib import Path

import numpy as np

from distributed_ofm.edge.features import (
    CALLEE_STATS, LOG_STATS, ROBUST_S, TRACE_STATS, TemplateSeverity, caller_sums, callee_from_sums,
    deviation, drop_inactive, log_stats, merge_sums, own_stats,
)
from distributed_ofm.edge.preprocessing.logs import BasicLogPreprocessor
from distributed_ofm.protocol import Modality

HISTORY_S = 2 * ROBUST_S
_NO_SUMS = np.array([0, 0, -np.inf, 0, 0, -np.inf, 0], dtype=np.float64)


class LiveItems:
    def __init__(self, node: int, node_of: dict[int, int], services: list[int], data: dict,
                 severity: TemplateSeverity, mantis: Callable[[np.ndarray], np.ndarray]):
        """data: logs {s: (ts [n], lines)}, spans {s: records [n, 7]}, clients [(start, callee, latency,
        gap, error)] of the local services, called [services]; times in Unix seconds."""
        self.node, self.node_of, self.services = node, node_of, services
        self.nodes = set(node_of.values()) | {node}
        self.logs, self.spans, self.clients = data["logs"], data["spans"], data["clients"]
        self.called = set(data["called"])
        self.severity, self.mantis = severity, mantis
        self.preprocess = BasicLogPreprocessor()
        self.templates = {s: [None] * len(lines) for s, (_, lines) in self.logs.items()}
        self.history: dict[int, list[tuple]] = {s: [] for s in services}  # (end s, log stats, trace stats)
        self.open: dict[int, dict] = {}
        self.closed: set[int] = set()

    def _entry(self, key: int) -> dict:
        return self.open.setdefault(key, {"own": {}, "sums": {}, "from": set()})

    def _log_stats(self, s: int, start: float, end: float) -> np.ndarray:
        if s not in self.logs:
            return np.zeros(len(LOG_STATS))
        ts, lines = self.logs[s]
        a, b = np.searchsorted(ts, start), np.searchsorted(ts, end)
        cache = self.templates[s]
        for i in range(a, b):
            if cache[i] is None:
                cache[i] = self.preprocess.template_message(lines[i])
        return log_stats(cache[a:b], lines[a:b], self.severity)

    def tick(self, key: int, start: float, end: float) -> dict[int, dict[int, np.ndarray]]:
        """Statistics of window [start, end) (Unix s). Returns this node's caller views per other node."""
        entry, window = self._entry(key), [(start, end)]
        for s in self.services:
            own = own_stats(self.spans[s], window)[0] if s in self.spans else np.full(len(TRACE_STATS), np.nan)
            entry["own"][s] = (self._log_stats(s, start, end), own)
        views = {n: {} for n in self.nodes - {self.node}}
        for callee, x in caller_sums(self.clients, window).items():
            n = self.node_of.get(callee)
            if n == self.node:
                entry["sums"].setdefault(callee, []).append(x[0])
            elif n is not None:
                views[n][callee] = x[0]
        entry["from"].add(self.node)
        return views

    def receive(self, key: int, from_node: int, sums: dict[int, np.ndarray]) -> bool:
        """False if the window was already closed (the view came too late)."""
        if key in self.closed:
            return False
        entry = self._entry(key)
        for callee, x in sums.items():
            entry["sums"].setdefault(callee, []).append(np.asarray(x, dtype=np.float64))
        entry["from"].add(from_node)
        return True

    def complete(self, key: int) -> bool:
        return key in self.open and self.open[key]["from"] >= self.nodes

    def close(self, key: int) -> None:
        """Store the window's statistics (with whatever caller views arrived; the node's own tick first)."""
        entry, end = self.open.pop(key), key / 1000
        self.closed.add(key)
        for s in self.services:
            log, own = entry["own"][s]
            callee = (callee_from_sums(merge_sums(entry["sums"].get(s, [_NO_SUMS]))[None])[0] if s in self.called
                      else np.full(len(CALLEE_STATS), np.nan))
            rows = self.history[s]
            bisect.insort(rows, (end, log, np.concatenate([own, callee])), key=lambda r: r[0])
            while rows[0][0] <= rows[-1][0] - HISTORY_S:
                rows.pop(0)

    def vector(self, service: int, modality: Modality, key: int, raw_metrics: np.ndarray | None) -> np.ndarray:
        """Item for the window ending at `key` (experiment ms); the window must be closed."""
        if modality == Modality.METRICS:
            return self.mantis(raw_metrics)
        if modality == Modality.LOGS and service not in self.logs:
            return np.zeros(4 * len(LOG_STATS), np.float32)
        end = key / 1000
        rows = [r for r in self.history[service] if r[0] <= end]
        if not rows or rows[-1][0] != end:
            raise KeyError(f"window ending {end} of service {service} is not closed")
        ends = np.array([r[0] for r in rows])
        if modality == Modality.LOGS:
            x = np.array([r[1] for r in rows])
            activity = x[:, 0]
        else:
            x = np.array([r[2] for r in rows])
            activity = np.nan_to_num(x[:, 0]) + np.nan_to_num(x[:, len(TRACE_STATS)])
        return deviation(ends, drop_inactive(ends, x, activity), [len(rows) - 1])[0]


def step_all(nodes: list[LiveItems], key: int, start: float, end: float) -> None:
    """One window for every node in one process, caller views exchanged directly (offline use)."""
    for n, views in enumerate([items.tick(key, start, end) for items in nodes]):
        for to, sums in views.items():
            nodes[to].receive(key, n, sums)
    for items in nodes:
        items.close(key)


def episode_data(dataset: Path, episode_name: str, vocab: dict[str, int], nodes: list[list[int]]) -> list[dict]:
    """Per node, the raw telemetry its services produce (`LiveItems` data), from one EADRO episode.

    Spans carry the trace-context fields (path, parent start); client spans carry the callee's
    server time. Unknown services are dropped.
    """
    from distributed_ofm.edge.data.loaders.eadro import EADROLoader
    from distributed_ofm.edge.features import client_records, span_records

    app, recording = episode_name.split("_", 1)
    path = dataset / app / "data" / recording
    loader = EADROLoader(str(dataset))
    logs, traces = loader._load_logs(str(path)), loader._load_traces(str(path))
    spans, clients = span_records(traces), client_records(traces)
    called = sorted({vocab[c] for rows in clients.values() for _, c, *_ in rows if c in vocab})
    out = []
    for services in nodes:
        names = {vocab_name: s for vocab_name, s in vocab.items() if s in services}
        node_logs = {}
        for name, s in names.items():
            if name in logs:
                lines = sorted((ts, msg) for ts, msg in logs[name].entries if ts is not None)
                node_logs[s] = (np.array([ts for ts, _ in lines]), [msg for _, msg in lines])
        out.append({
            "logs": node_logs,
            "spans": {s: spans[name] for name, s in names.items() if name in spans},
            "clients": [(start, vocab[callee], latency, gap, err) for name in names for start, callee, latency, gap, err
                        in clients.get(name, []) if callee in vocab],
            "called": called,
        })
    return out
