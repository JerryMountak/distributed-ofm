"""Per-node controller: picks length/bits per item within a byte allowance.

Rule: send every wanted item at the richest uniform (length, bits) level that
fits the allowance, but no richer than the level cap (config `level_cap`:
the cheapest level within a fixed margin of the best validation score,
scripts/select_level.py). If even the cheapest level does not fit, send items at the
cheapest level in priority order until the allowance is used; the rest are not
sent. Earlier items therefore never get less detail than later ones.
With a fixed level (comparison switches fixed_fidelity and periodic_full),
every wanted item is sent at that level whatever the allowance.
"""

from __future__ import annotations

from distributed_ofm.protocol.messages import (
    RAW_BITS,
    EvidenceReply,
    Purpose,
    item_wire_size,
    wire_size,
)

LENGTHS = (8, 16, 32, 64, 128, 256)
BITS = (2, 4, 8, RAW_BITS)
LEVELS = sorted(((n, b) for n in LENGTHS for b in BITS), key=lambda lb: (item_wire_size(*lb), lb))
REPLY_BASE = wire_size(EvidenceReply(0, Purpose.ROUTINE, 0, 0, ()))


def allocate(wanted: list, budget_bytes: int, fixed: tuple[int, int] | None = None,
             cap: tuple[int, int] | None = None) -> list[tuple[object, int, int]]:
    """Return (item, length, bits) for the items to send, in the given priority order."""
    if fixed is not None:
        return [(item, *fixed) for item in wanted]
    levels = LEVELS if cap is None else LEVELS[:LEVELS.index(tuple(cap)) + 1]
    room = budget_bytes - REPLY_BASE
    if not wanted or room <= 0:
        return []
    fitting = [lb for lb in levels if len(wanted) * item_wire_size(*lb) <= room]
    if fitting:
        return [(item, *fitting[-1]) for item in wanted]
    cheapest = LEVELS[0]
    count = room // item_wire_size(*cheapest)
    return [(item, *cheapest) for item in wanted[:count]]
