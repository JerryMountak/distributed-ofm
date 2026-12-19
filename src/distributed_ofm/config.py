"""One run configuration: W, De, Tr, round deadline, uplink budget profile,
queue order, escalation limits, seeds and the comparison switches.

Times are whole seconds: the data has one metric sample per second, so no
interval can be finer. Load with `load_config(path)`; unknown keys are errors.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

QUEUE_CLASSES = ("alarm", "escalation", "routine")
FIDELITY_LENGTHS, FIDELITY_BITS = (8, 16, 32, 64, 128, 256), (2, 4, 8, 32)  # 32 = raw float32
SWITCHES = ("fixed_fidelity", "alarm_escalation_off", "fixed_suspects", "periodic_full")


@dataclass(frozen=True)
class CapacityDrop:
    """Scheduled capacity drop at t_c: rate is multiplied by (1 - depth)."""

    start_s: int  # t_c, from the start of the run
    depth: float  # fraction of the rate removed, 0 < depth < 1
    duration_s: int


@dataclass(frozen=True)
class BudgetProfile:
    """Shared uplink rate for the SUM of edge traffic; the cloud splits it into per-node shares."""

    rate_bytes_per_s: float
    drop: CapacityDrop | None = None

    def rate_at(self, t_s: float) -> float:
        d = self.drop
        if d is not None and d.start_s <= t_s < d.start_s + d.duration_s:
            return self.rate_bytes_per_s * (1 - d.depth)
        return self.rate_bytes_per_s

    def _next_change(self, t_s: float) -> float:
        d = self.drop
        points = () if d is None else (d.start_s, d.start_s + d.duration_s)
        return min((p for p in points if p > t_s), default=float("inf"))

    def bytes_between(self, start_s: float, end_s: float) -> float:
        """Bytes the link can carry from start_s to end_s."""
        total, t = 0.0, start_s
        while t < end_s:
            step = min(self._next_change(t), end_s)
            total += (step - t) * self.rate_at(t)
            t = step
        return total

    def finish_time(self, start_s: float, size_bytes: int) -> float:
        """Time at which `size_bytes` started at `start_s` have been sent."""
        t, remaining = start_s, float(size_bytes)
        while True:
            rate, change = self.rate_at(t), self._next_change(t)
            if remaining <= (change - t) * rate:
                return t + remaining / rate
            remaining -= (change - t) * rate
            t = change


@dataclass(frozen=True)
class EscalationLimits:
    stable_diagnoses: int = 3  # exit after this many consecutive equal (or non-anomalous) diagnoses
    max_duration_s: int = 600  # exit after this long in any case
    lookback_s: int = 0  # how far back a request may name a window; 0 = latest only
    neighbour_hops: int = 1  # dependency neighbours added to requests


@dataclass(frozen=True)
class DofmConfig:
    window_s: int  # W
    edge_check_interval_s: int  # De
    routine_interval_s: int  # Tr
    budget: BudgetProfile
    edge_nodes: int = 3
    escalation: EscalationLimits = EscalationLimits()
    round_deadline_fraction: float = 0.5  # deadline = fraction * Tr after the round request
    queue_order: tuple[str, ...] = QUEUE_CLASSES  # uplink queue classes, highest priority first
    seeds: tuple[int, ...] = (42,)
    # comparison switches: config flags on the same code path, at most one per run
    fixed_fidelity: tuple[int, int] | None = None  # Exp 2: (length, bits) for every item, no controller
    alarm_escalation_off: bool = False  # Exp 3: notices are sent but never start or widen an escalation
    fixed_suspects: bool = False  # Exp 4: anchor and its neighbours, all modalities, set fixed at entry
    periodic_full: bool = False  # Exp 5: rounds only, full length and precision; no local checks, no escalation
    # edge items: True = live from raw telemetry (statistics, MiniLM, Mantis); False = replay
    # the cached items, which equal them (live only for the edge-time measurements)
    live_items: bool = False
    # richest (length, bits) the controller may choose; None = no cap
    level_cap: tuple[int, int] | None = None

    @property
    def switch(self) -> str | None:
        on = [name for name in SWITCHES if getattr(self, name) not in (None, False)]
        return on[0] if on else None

    def __post_init__(self) -> None:
        for name in ("window_s", "edge_check_interval_s", "routine_interval_s"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a whole number of seconds >= 1")
        if self.edge_check_interval_s > self.routine_interval_s:
            raise ValueError("De must not exceed Tr")
        if not 0 < self.round_deadline_fraction <= 1:
            raise ValueError("round_deadline_fraction must be in (0, 1]")
        if sorted(self.queue_order) != sorted(QUEUE_CLASSES):
            raise ValueError(f"queue_order must order exactly {QUEUE_CLASSES}")
        if self.budget.rate_bytes_per_s <= 0:
            raise ValueError("budget rate must be positive")
        drop = self.budget.drop
        if drop is not None and (not 0 < drop.depth < 1 or drop.duration_s < 1 or drop.start_s < 0):
            raise ValueError("capacity drop needs 0 < depth < 1, duration >= 1 s, start >= 0")
        e = self.escalation
        if e.stable_diagnoses < 1 or e.max_duration_s < 1 or e.lookback_s < 0 or e.neighbour_hops < 0:
            raise ValueError("invalid escalation limits")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if self.edge_nodes < 1:
            raise ValueError("at least one edge node is required")
        if sum(getattr(self, name) not in (None, False) for name in SWITCHES) > 1:
            raise ValueError(f"at most one comparison switch per run: {SWITCHES}")
        for name in ("fixed_fidelity", "level_cap"):
            f = getattr(self, name)
            if f is not None and (len(f) != 2 or f[0] not in FIDELITY_LENGTHS or f[1] not in FIDELITY_BITS):
                raise ValueError(f"{name} must be (length in {FIDELITY_LENGTHS}, bits in {FIDELITY_BITS})")

    @property
    def edge_fixed_level(self) -> tuple[int, int] | None:
        """The (length, bits) every edge item uses, or None for the controller."""
        return (max(FIDELITY_LENGTHS), max(FIDELITY_BITS)) if self.periodic_full else self.fixed_fidelity

    @property
    def round_deadline_s(self) -> float:
        return self.round_deadline_fraction * self.routine_interval_s

    def node_services(self, services: dict[str, int]) -> list[list[int]]:
        """Service indices per edge node: round-robin over sorted service names."""
        nodes: list[list[int]] = [[] for _ in range(self.edge_nodes)]
        for i, name in enumerate(sorted(services)):
            nodes[i % self.edge_nodes].append(services[name])
        return nodes

    @property
    def buffer_s(self) -> int:
        """Minimum raw buffer length per modality: max(Tr, lookback) + W, so no request asks for dropped data."""
        return max(self.routine_interval_s, self.escalation.lookback_s) + self.window_s


def _build(cls, data: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known - {"_comment"}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return {k: v for k, v in data.items() if k in known}


def load_config(path: Path | str) -> DofmConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    top = _build(DofmConfig, raw)
    budget = _build(BudgetProfile, top.pop("budget"))
    if budget.get("drop") is not None:
        budget["drop"] = CapacityDrop(**_build(CapacityDrop, budget["drop"]))
    top["budget"] = BudgetProfile(**budget)
    if "escalation" in top:
        top["escalation"] = EscalationLimits(**_build(EscalationLimits, top["escalation"]))
    for name in ("queue_order", "seeds", "fixed_fidelity", "level_cap"):
        if top.get(name) is not None:
            top[name] = tuple(top[name])
    return DofmConfig(**top)
