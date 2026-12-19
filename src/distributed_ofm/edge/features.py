"""Edge-side log and trace items: deviation from the service's own recent baseline.

Per service and window an edge node computes a few statistics from its own
logs and spans, then expresses each as a z-score against two baselines of the
same service: the previous 10 minutes (mean/sd) and the previous 30 minutes
(median/MAD), both ending one window length before the current window. The
item carries no service identity, so the cloud model ranks services by how
much they changed, not by which service they are.

  log item:   lines, error lines, distinct templates, severity max/mean
  trace item: the service's own spans (TRACE_STATS) and what its callers'
              client spans saw when calling it (CALLEE_STATS)

Severity is a zero-shot MiniLM score: similarity of each log template to a
fixed list of failure phrases. Templates are embedded once and cached.
Callee statistics are computed on the caller's node as mergeable sums
(CALLER_SUMS) and sent to the callee's node over the edge site's network,
where they are merged before the item is built (the reply is assumed to carry
the callee's server time, for the gap). Transit = span start - parent start (the parent's start travels in
the trace context together with the call path).
"""

from __future__ import annotations

import re
import warnings
import zlib
from collections.abc import Callable, Iterable

import numpy as np

from distributed_ofm.edge.data.extractors.stv import _span_service_records
from distributed_ofm.edge.data.schemas import Trace

LOG_STATS = ("lines", "error_lines", "templates", "severity_max", "severity_mean")
TRACE_STATS = ("spans", "self_mean", "self_max", "duration_mean", "duration_max",
               "errors", "transit_mean", "transit_max", "orphans", "paths")
CALLEE_STATS = ("calls", "latency_mean", "latency_max", "gap_mean", "gap_max", "errors")
CALLER_SUMS = ("calls", "latency_sum", "latency_max", "gaps", "gap_sum", "gap_max", "errors")
FAILURE_PHRASES = ("error", "exception", "failed", "timeout", "connection refused",
                   "connection reset", "service unavailable", "retry")
ERROR_WORDS = re.compile(r"ERROR|WARN|[Ee]xception|[Ee]rror|[Ff]ail|[Tt]imeout|[Rr]efused|[Rr]eset")

ROLLING_S, ROBUST_S, GAP_S = 600, 1800, 60  # baselines end one window (60 s) before the current window end
MIN_WINDOWS, SD_FLOOR, CLIP, SCALE = 3, 0.1, 20.0, 5.0


class TemplateSeverity:
    """Max cosine similarity of a template to FAILURE_PHRASES; MiniLM runs once per new template."""

    def __init__(self, embed: Callable[[list[str]], np.ndarray]):
        self.embed = embed  # texts -> L2-normalized embeddings [n, d]
        self.anchors = embed(list(FAILURE_PHRASES))
        self.cache: dict[str, float] = {}
        self.encoder_runs = 0

    def __call__(self, templates: Iterable[str]) -> np.ndarray:
        templates = list(templates)
        new = sorted({t for t in templates if t not in self.cache})
        if new:
            self.encoder_runs += len(new)
            for t, s in zip(new, (self.embed(new) @ self.anchors.T).max(1)):
                self.cache[t] = float(s)
        return np.array([self.cache[t] for t in templates], dtype=np.float64)


def log_stats(templates: list[str], raw_lines: list[str], severity: TemplateSeverity) -> np.ndarray:
    """LOG_STATS for one service window; zeros for a silent window."""
    if not templates:
        return np.zeros(len(LOG_STATS))
    unique, counts = np.unique(templates, return_counts=True)
    sev = severity(unique)
    return np.array([len(templates), sum(bool(ERROR_WORDS.search(m)) for m in raw_lines), len(unique),
                     sev.max(), (sev * counts).sum() / counts.sum()])


def _windowed(starts: np.ndarray, windows: list[tuple[float, float]]):
    """Index slices of time-sorted `starts` per [start, end) window."""
    order = np.argsort(starts, kind="stable")
    ts = starts[order]
    for lo, hi in windows:
        yield order[np.searchsorted(ts, lo):np.searchsorted(ts, hi)]


def span_records(traces: list[Trace]) -> dict[str, np.ndarray]:
    """Per service, its own spans as its node sees them [n, 7]: start s, self ms (own children
    only), duration ms, error, transit ms (NaN for roots), orphan, path id (trace context)."""
    rows: dict[str, list] = {}
    for trace in traces:
        for span, (own, _, path, self_ms, start_us, err, transit, orphan) in zip(
                trace.spans, _span_service_records(trace, local_self=True)):
            rows.setdefault(own, []).append((start_us / 1e6, self_ms, (span.duration or 0) / 1000, err,
                                             np.nan if transit is None else transit, orphan,
                                             zlib.crc32(path.encode())))
    return {s: np.array(r, dtype=np.float64) for s, r in rows.items()}


def client_records(traces: list[Trace]) -> dict[str, list[tuple]]:
    """Per calling service, its client spans: (start s, callee, latency ms, gap ms, error).

    gap = client duration - the callee's server-span duration (NaN without one);
    the reply is assumed to carry the server time.
    """
    rows: dict[str, list] = {}
    for trace in traces:
        server: dict[str, float] = {}
        by_id = {s.span_id: s for s in trace.spans}
        for s in trace.spans:
            parent = by_id.get(str(s.parent_id)) if s.parent_id is not None else None
            if parent is not None and parent.kind == "client" and s.service != parent.service:
                server.setdefault(parent.span_id, (s.duration or 0) / 1000)
        for s in trace.spans:
            if s.kind == "client" and s.peer and s.peer != s.service:
                latency = (s.duration or 0) / 1000
                rows.setdefault(s.service, []).append(
                    (s.start_ts / 1e6, s.peer, latency, latency - server.get(s.span_id, np.nan), s.error))
    return rows


def own_stats(records: np.ndarray, windows: list[tuple[float, float]]) -> np.ndarray:
    """TRACE_STATS [N, 10] from one service's span records. No spans in a window: spans = 0, rest NaN."""
    x = np.full((len(windows), len(TRACE_STATS)), np.nan)
    for w, k in enumerate(_windowed(records[:, 0], windows)):
        x[w, 0] = len(k)
        if len(k):
            a, t = records[k], records[k, 4]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN transit (root spans only)
                x[w, 1:] = [a[:, 1].mean(), a[:, 1].max(), a[:, 2].mean(), a[:, 2].max(), a[:, 3].sum(),
                            np.nanmean(t), np.nanmax(t), a[:, 5].sum(), len(np.unique(a[:, 6]))]
    return x


def caller_sums(records: list[tuple], windows: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    """Per callee: CALLER_SUMS [N, 7] over the given client records. Sums and maxima, so the
    views of several caller nodes merge exactly (`merge_sums`)."""
    by_callee: dict[str, list] = {}
    for start, callee, latency, gap, err in records:
        by_callee.setdefault(callee, []).append((start, latency, gap, err))
    out = {}
    for callee, r in by_callee.items():
        a = np.array(r, dtype=np.float64)
        x = np.zeros((len(windows), len(CALLER_SUMS)))
        x[:, [2, 5]] = -np.inf
        for w, k in enumerate(_windowed(a[:, 0], windows)):
            if len(k):
                g = a[k, 2][np.isfinite(a[k, 2])]
                x[w] = [len(k), a[k, 1].sum(), a[k, 1].max(), len(g), g.sum(), g.max() if len(g) else -np.inf,
                        a[k, 3].sum()]
        out[callee] = x
    return out


def merge_sums(parts: list[np.ndarray]) -> np.ndarray:
    total = np.sum(parts, 0)
    total[..., [2, 5]] = np.max(parts, 0)[..., [2, 5]]
    return total


def callee_from_sums(x: np.ndarray) -> np.ndarray:
    """CALLEE_STATS [N, 6] from merged CALLER_SUMS. No calls in a window: calls = 0, rest NaN."""
    calls, gaps = x[:, 0], x[:, 3]
    with np.errstate(all="ignore"):
        out = np.stack([calls, x[:, 1] / calls, x[:, 2], x[:, 4] / gaps, x[:, 5], x[:, 6]], 1)
    out[calls == 0, 1:] = np.nan
    out[(calls > 0) & (gaps == 0), 3:5] = np.nan
    return out


def trace_stats(traces: list[Trace], windows: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    """Per service: TRACE_STATS [N, 10] from its own spans (ms)."""
    return {s: own_stats(r, windows) for s, r in span_records(traces).items()}


def callee_stats(traces: list[Trace], windows: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    """Per called service: CALLEE_STATS [N, 6] from all callers' client spans (ms)."""
    records = [r for rows in client_records(traces).values() for r in rows]
    return {s: callee_from_sums(x) for s, x in caller_sums(records, windows).items()}


def drop_inactive(ends: np.ndarray, x: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Rows with no activity (count) in the last ROBUST_S seconds, current window included, become NaN."""
    x = x.copy()
    for i, t in enumerate(ends):
        recent = (ends > t - ROBUST_S) & (ends <= t)
        if not np.nansum(count[recent]) > 0:
            x[i] = np.nan
    return x


def deviation(ends: np.ndarray, x: np.ndarray, rows: list[int] | None = None) -> np.ndarray:
    """Causal item [T, 4k] from raw stats x [T, k] (NaN = not observed), window ends in seconds.

    [z vs rolling 10 min mean/sd | z vs 30 min median/MAD | availability flags]; values are
    log1p'd first. An item with no finite z is all zeros (absent). `rows`: only these rows.
    """
    rows = list(range(len(ends))) if rows is None else rows
    v = np.log1p(np.maximum(x, 0))
    k = x.shape[1]
    z = np.full((len(rows), 2 * k), np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for r, i in enumerate(rows):
            t = ends[i]
            for j, (span, robust) in enumerate(((ROLLING_S, False), (ROBUST_S, True))):
                past = v[(ends >= t - span - 1e-6) & (ends <= t - GAP_S + 1e-6)]
                if len(past) < MIN_WINDOWS:
                    continue
                if robust:
                    mu = np.nanmedian(past, 0)
                    sd = 1.4826 * np.nanmedian(np.abs(past - mu), 0)
                else:
                    mu, sd = np.nanmean(past, 0), np.nanstd(past, 0)
                z[r, j * k:(j + 1) * k] = np.clip((v[i] - mu) / (sd + SD_FLOOR), -CLIP, CLIP) / SCALE
    item = np.concatenate([np.nan_to_num(z), np.isfinite(z)], -1).astype(np.float32)
    item[~np.isfinite(z).any(-1)] = 0
    return item
