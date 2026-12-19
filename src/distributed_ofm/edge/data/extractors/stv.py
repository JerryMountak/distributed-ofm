from __future__ import annotations

from collections.abc import Iterable

import torch

from distributed_ofm.edge.data.schemas import Trace

UNKNOWN_PATH = "<unknown>"
PATH_SEP = ">"

# Per-cell stats; the densified vector concatenates one (n+1)-wide block per stat:
#   [ mean(n+1) | count(n+1) | max(n+1) ]  -> dim = len(stats) * (n+1)
# mean/max = latency (ms), count = #spans. All blocks are log1p'd when log_scale=True.
STV_STATS = ("mean", "count", "max")

# Network-fault stats (need v2 8-element cells, see window_service_stats):
#   err   — #spans with an error marker (Jaeger `error` tag / HTTP status>=400)
#   tmean — mean transit gap (child.start_ts - parent.start_ts, ms), attributed
#           to the callee
#   tmax  — worst single transit gap
#   orph  — #spans whose parent span is missing from the trace


def _stack_stats(
    means: torch.Tensor,
    cnts: torch.Tensor,
    maxs: torch.Tensor,
    stats: tuple[str, ...],
    log_scale: bool,
    extra: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Concatenate the requested per-cell stat blocks along the last dim.

    Each block tensor is (..., n+1); the result is (..., len(stats)*(n+1)).
    `extra` supplies the extended blocks (err/tmean/tmax/orph).
    """
    lookup = {"mean": means, "count": cnts, "max": maxs, **(extra or {})}
    blocks = []
    for name in stats:
        if name not in lookup:
            raise ValueError(f"unknown stat '{name}'; choose from {tuple(lookup)}")
        x = lookup[name]
        blocks.append(torch.log1p(x) if log_scale else x)
    return torch.cat(blocks, dim=-1).to(torch.float32)


def _span_call_paths(trace: Trace) -> list[tuple[str, float, float]]:
    """For each span, return (path_key, duration_ms, start_ts_us).

    path_key is the service chain root->span joined by PATH_SEP, e.g.
    "nginx-web-server>compose-post-service>text-service".
    Orphan spans (parent_id missing from this trace) are treated as roots.
    """
    spans = trace.spans
    if not spans:
        return []

    id_to_idx: dict[str, int] = {s.span_id: i for i, s in enumerate(spans)}
    parent_idx: list[int | None] = []
    for s in spans:
        pid = s.parent_id
        parent_idx.append(id_to_idx.get(str(pid)) if pid is not None else None)

    out: list[tuple[str, float, float]] = []
    n = len(spans)
    for i, s in enumerate(spans):
        # Walk to root collecting services (guarding against cycles).
        chain: list[str] = []
        cur: int | None = i
        seen = set()
        steps = 0
        while cur is not None and cur not in seen and steps <= n:
            seen.add(cur)
            chain.append(spans[cur].service)
            cur = parent_idx[cur]
            steps += 1
        chain.reverse()
        path_key = PATH_SEP.join(chain)
        duration_ms = max(0.0, float(s.duration or 0.0)) / 1000.0  # us -> ms
        out.append((path_key, duration_ms, float(s.start_ts or 0.0)))
    return out


def build_path_vocab(
    traces_iter: Iterable[Trace],
    max_paths: int | None = 512,
    min_count: int = 1,
) -> dict[str, int]:
    """Build the global path vocabulary from all traces.

    Args:
        traces_iter: iterable of Trace across the whole dataset.
        max_paths: keep at most this many most-frequent paths (None = keep all).
        min_count: drop paths observed fewer than this many times.

    Returns:
        Ordered dict {path_key -> index} for indices [0, P). The reserved
        UNKNOWN_PATH slot lives at index P (== len(vocab)) and is NOT included
        in this mapping; callers use n_paths = len(vocab) and unknown = n_paths.
    """
    from collections import Counter

    counts: Counter = Counter()
    for trace in traces_iter:
        for path_key, _dur, _ts in _span_call_paths(trace):
            counts[path_key] += 1

    items = [(p, c) for p, c in counts.items() if c >= min_count]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    if max_paths is not None:
        items = items[:max_paths]

    return {path_key: idx for idx, (path_key, _c) in enumerate(items)}


# {path_key: [sum_latency_ms, count, max_latency_ms]} per window.
WindowStats = dict[str, list[float]]


def window_path_stats(
    traces: list[Trace],
    windows: list[tuple[float, float]],
) -> list[WindowStats]:
    """Per-window sparse {path: [sum_ms, count, max_ms]} over span occurrences.

    Vocabulary-independent, so a train-only vocab can be applied later
    (see densify_stats). Windows are in seconds, span timestamps in microseconds.
    """
    bounds_us = [(start * 1e6, end * 1e6) for (start, end) in windows]
    stats: list[WindowStats] = [dict() for _ in windows]
    for trace in traces:
        for path_key, dur_ms, start_us in _span_call_paths(trace):
            for w, (lo, hi) in enumerate(bounds_us):
                if lo <= start_us < hi:
                    cell = stats[w].get(path_key)
                    if cell is None:
                        stats[w][path_key] = [dur_ms, 1.0, dur_ms]
                    else:
                        cell[0] += dur_ms
                        cell[1] += 1.0
                        if dur_ms > cell[2]:
                            cell[2] = dur_ms
    return stats


def densify_stats(
    stats_list: list[WindowStats],
    path_to_idx: dict[str, int],
    n_paths: int,
    log_scale: bool = True,
    stats: tuple[str, ...] = STV_STATS,
) -> torch.Tensor:
    """Densify per-window stats into (len, len(stats)*(n_paths+1)) vectors.

    Unknown paths aggregate into the reserved bucket at index n_paths.
    """
    W = len(stats_list)
    dim = n_paths + 1
    sums = torch.zeros((W, dim), dtype=torch.float64)
    cnts = torch.zeros((W, dim), dtype=torch.float64)
    maxs = torch.zeros((W, dim), dtype=torch.float64)
    for w, ws in enumerate(stats_list):
        for path_key, (s, c, m) in ws.items():
            col = path_to_idx.get(path_key, n_paths)
            sums[w, col] += s
            cnts[w, col] += c
            if m > maxs[w, col]:
                maxs[w, col] = m
    means = torch.where(cnts > 0, sums / cnts.clamp(min=1.0), torch.zeros_like(sums))
    return _stack_stats(means, cnts, maxs, stats, log_scale)


def build_window_stv(
    traces: list[Trace],
    windows: list[tuple[float, float]],
    path_to_idx: dict[str, int],
    n_paths: int,
    log_scale: bool = True,
    stats: tuple[str, ...] = STV_STATS,
) -> torch.Tensor:
    """Build per-window STV vectors over a fixed vocab.

    Thin wrapper over window_path_stats + densify_stats.
    """
    return densify_stats(window_path_stats(traces, windows), path_to_idx, n_paths, log_scale, stats)


# Per-service STV: one vector per (window, service), shape (W, S, len(stats)*(K+1)).
# Each span is attributed to its own service, using exclusive self-latency
# (duration minus direct children), so a slow path does not light up every ancestor.


def _span_service_records(trace: Trace, local_self: bool = False):
    """Per span: (own_service, parent_service|None, path_key, self_ms, start_us,
    error, transit_ms|None, orphan).

    self_ms = max(0, duration - sum(direct-children durations)) in ms. With
    `local_self`, only children of the span's own service are subtracted: what
    the service itself can see, so an edge node computes it without spans from
    other nodes (the path key comes with the trace context).
    transit_ms = max(0, start - parent.start) in ms (None for roots/orphans).
    Orphan spans are treated as roots for the path chain.
    """
    spans = trace.spans
    if not spans:
        return []

    id_to_idx: dict[str, int] = {s.span_id: i for i, s in enumerate(spans)}
    parent_idx: list[int | None] = [id_to_idx.get(str(s.parent_id)) if s.parent_id is not None else None for s in spans]

    child_dur = [0.0] * len(spans)
    for i, s in enumerate(spans):
        p = parent_idx[i]
        if p is not None and (not local_self or spans[p].service == s.service):
            child_dur[p] += max(0.0, float(s.duration or 0.0))

    out = []
    n = len(spans)
    for i, s in enumerate(spans):
        chain: list[str] = []
        cur: int | None = i
        seen = set()
        steps = 0
        while cur is not None and cur not in seen and steps <= n:
            seen.add(cur)
            chain.append(spans[cur].service)
            cur = parent_idx[cur]
            steps += 1
        chain.reverse()
        path_key = PATH_SEP.join(chain)
        p = parent_idx[i]
        parent_service = spans[p].service if p is not None else None
        self_ms = max(0.0, float(s.duration or 0.0) - child_dur[i]) / 1000.0  # us -> ms
        transit_ms = (
            max(0.0, float(s.start_ts or 0.0) - float(spans[p].start_ts or 0.0)) / 1000.0 if p is not None else None
        )
        orphan = s.parent_id is not None and p is None
        out.append(
            (
                s.service,
                parent_service,
                path_key,
                self_ms,
                float(s.start_ts or 0.0),
                bool(getattr(s, "error", False)),
                transit_ms,
                orphan,
            )
        )
    return out


# Per-service stat cell, either:
#   legacy (len 3): [sum_self_ms, count, max_self_ms]
#   v2     (len 8): [sum_self_ms, count, max_self_ms, err_count,
#                    transit_sum_ms, transit_count, transit_max_ms, orphan_count]
ServiceWindowStats = dict[tuple[str, str], list[float]]


def window_service_stats(
    traces: list[Trace],
    windows: list[tuple[float, float]],
) -> list[ServiceWindowStats]:
    """Per-window sparse {(service, key): cell} over spans, where key is the
    span's full root->span call path (terminating at the span's own service).

    Vocabulary-independent, so a train-only vocab can be applied later via
    densify_service_stats.
    """
    bounds_us = [(start * 1e6, end * 1e6) for (start, end) in windows]
    stats: list[ServiceWindowStats] = [dict() for _ in windows]
    for trace in traces:
        for own, _parent, key, self_ms, start_us, err, transit_ms, orphan in _span_service_records(trace):
            for w, (lo, hi) in enumerate(bounds_us):
                if lo <= start_us < hi:
                    cell = stats[w].get((own, key))
                    if cell is None:
                        cell = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        stats[w][(own, key)] = cell
                    cell[0] += self_ms
                    cell[1] += 1.0
                    if self_ms > cell[2]:
                        cell[2] = self_ms
                    if err:
                        cell[3] += 1.0
                    if transit_ms is not None:
                        cell[4] += transit_ms
                        cell[5] += 1.0
                        if transit_ms > cell[6]:
                            cell[6] = transit_ms
                    if orphan:
                        cell[7] += 1.0
    return stats


def service_vocab_from_stats(
    stats_iter: Iterable[ServiceWindowStats],
    max_keys: int | None = 512,
    min_count: int = 1,
) -> dict[str, int]:
    """Build a key vocab (shared across services) from per-service window stats.

    The vocab is over keys, not (service, key) pairs: every service indexes the
    same key columns.
    """
    from collections import Counter

    counts: Counter = Counter()
    for ws in stats_iter:
        for (_svc, key), cell in ws.items():
            counts[key] += cell[1]
    items = [(k, c) for k, c in counts.items() if c >= min_count]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    if max_keys is not None:
        items = items[:max_keys]
    return {key: idx for idx, (key, _c) in enumerate(items)}


def densify_service_stats(
    stats_list: list[ServiceWindowStats],
    key_to_idx: dict[str, int],
    n_keys: int,
    service_to_idx: dict[str, int],
    log_scale: bool = True,
    stats: tuple[str, ...] = STV_STATS,
) -> torch.Tensor:
    """Densify per-service window stats into (W, S, len(stats)*(n_keys+1)) vectors.

    Unknown keys aggregate into the reserved bucket at index n_keys. Services
    absent from service_to_idx are dropped.
    """
    W = len(stats_list)
    S = len(service_to_idx)
    dim = n_keys + 1
    need_ext = any(s in ("err", "tmean", "tmax", "orph") for s in stats)
    sums = torch.zeros((W, S, dim), dtype=torch.float64)
    cnts = torch.zeros((W, S, dim), dtype=torch.float64)
    maxs = torch.zeros((W, S, dim), dtype=torch.float64)
    if need_ext:
        errs = torch.zeros((W, S, dim), dtype=torch.float64)
        tsum = torch.zeros((W, S, dim), dtype=torch.float64)
        tcnt = torch.zeros((W, S, dim), dtype=torch.float64)
        tmax = torch.zeros((W, S, dim), dtype=torch.float64)
        orph = torch.zeros((W, S, dim), dtype=torch.float64)
    saw_cell, saw_ext = False, False
    for w, ws in enumerate(stats_list):
        for (svc, key), cell in ws.items():
            saw_cell = True
            si = service_to_idx.get(svc)
            if si is None:
                continue
            col = key_to_idx.get(key, n_keys)
            s, c, m = cell[0], cell[1], cell[2]
            sums[w, si, col] += s
            cnts[w, si, col] += c
            if m > maxs[w, si, col]:
                maxs[w, si, col] = m
            if need_ext and len(cell) >= 8:
                saw_ext = True
                errs[w, si, col] += cell[3]
                tsum[w, si, col] += cell[4]
                tcnt[w, si, col] += cell[5]
                if cell[6] > tmax[w, si, col]:
                    tmax[w, si, col] = cell[6]
                orph[w, si, col] += cell[7]
    means = torch.where(cnts > 0, sums / cnts.clamp(min=1.0), torch.zeros_like(sums))
    extra = None
    if need_ext:
        if saw_cell and not saw_ext:
            raise ValueError(
                "extended stats (err/tmean/tmax/orph) requested but the stats cache "
                "has legacy 3-element cells — rebuild it with the v2 extractor"
            )
        tmean = torch.where(tcnt > 0, tsum / tcnt.clamp(min=1.0), torch.zeros_like(tsum))
        extra = {"err": errs, "tmean": tmean, "tmax": tmax, "orph": orph}
    return _stack_stats(means, cnts, maxs, stats, log_scale, extra)
