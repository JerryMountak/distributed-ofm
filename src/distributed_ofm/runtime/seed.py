"""The routine round before t_f, when it falls before the start of a case run.

A case run starts when the previous fault ends, and its first round needs a full window, so for
large fault offsets (long Tr) the round t_f - offset is before the run's first round. A system in
steady state would have run it, and its items are what the cloud reuses for services an
escalation does not request. `seed_replies` builds that round's replies as the edges would have
(same item order, controller and encoder, the arm's share of the link) and the time each would
have reached the cloud through the shared uplink (node order). The cloud stores each reply at that
time, without a diagnosis (CloudNode `seed`); replies that would arrive after the run are dropped.
"""

from __future__ import annotations

import math

from distributed_ofm.config import DofmConfig
from distributed_ofm.edge.round_controller import allocate
from distributed_ofm.edge.telemetry import Window
from distributed_ofm.protocol.messages import (
    EvidenceItem,
    EvidenceReply,
    Purpose,
    wire_size,
)
from distributed_ofm.runtime.edge_node import routine_wanted

SEED_ROUND = 0  # reference of seeded replies (they are never matched to a round deadline)


def seed_replies(cfg: DofmConfig, node_windows: list[list[Window]], issue_ms: int, encoder) -> list[tuple[int, EvidenceReply]]:
    """(arrival ms, reply) per node for the round issued at `issue_ms` (window end = issue time)."""
    deadline_ms = issue_ms + round(1000 * cfg.round_deadline_s)
    share = math.floor(cfg.budget.bytes_between(issue_ms / 1000, deadline_ms / 1000) / cfg.edge_nodes)
    out, queued = [], 0
    for node, windows in enumerate(node_windows):
        window = next((w for w in windows if w.end_ms == issue_ms), None)
        if window is None:
            continue
        plan = allocate(routine_wanted(window), share, cfg.edge_fixed_level, cfg.level_cap)
        items = tuple(EvidenceItem.from_vector(encoder.encode(m, window.cells[(s, m)], "seed"), s, m, length, bits)
                      for (s, m), length, bits in plan)
        if not items:
            continue
        reply = EvidenceReply(node, Purpose.ROUTINE, SEED_ROUND, issue_ms, items)
        queued += wire_size(reply)
        out.append((math.ceil(1000 * cfg.budget.finish_time(issue_ms / 1000, queued)), reply))
    return out
