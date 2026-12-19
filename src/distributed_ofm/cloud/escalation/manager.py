"""Escalation: targeted evidence requests after an alarm or a suspicious round.

Runs separately from the routine round scheduler.

Entry: an AlarmNotice, or a round diagnosis that shows an anomaly or an
uncertain root cause. While active, the cloud requests the latest window of
the suspected services and their dependency neighbours, all modalities
every De; priority = the cloud's root-cause rank. Each escalation request
is diagnosed once, after all its replies or at its deadline; a new top-1
outside the requested set widens it.

Exit: the same anomalous top-1 for `stable_diagnoses` consecutive
diagnoses; a healthy verdict after an alarm entry (decoy); `stable_diagnoses`
consecutive non-anomalous (healthy or uncertain) diagnoses, whatever the entry
("quiet"); or `max_duration_s`. After a stable exit the service is "diagnosed" with the
predicted fault class and cannot re-enter until a diagnosis says healthy or
names another fault class for it. After the exit only local checks and
routine rounds run until the next entry.

Comparison switches: `alarm_entry=False` (Exp 3) ignores notices;
`round_entry=False` (with the former: Exp 5) never starts from a round;
`fixed_suspects` (Exp 4) requests the anchor (the entry suspect) and its
neighbours, all modalities, every De, anchor first, and never widens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from distributed_ofm.config import EscalationLimits
from distributed_ofm.protocol import Modality
from distributed_ofm.protocol.messages import WantedItem

MODALITIES = (Modality.METRICS, Modality.LOGS, Modality.TRACES)


@dataclass(frozen=True)
class Verdict:
    """What one diagnosis says. anomaly=None: no verdict (e.g. stub model)."""

    anomaly: bool | None
    ranking: tuple[int, ...] = ()  # services, most likely root cause first
    uncertain: bool = False
    fault: int | None = None  # predicted fault class, if the model gives one


def neighbourhood(graph: dict[int, set[int]], services: set[int], hops: int) -> set[int]:
    reach = set(services)
    for _ in range(hops):
        reach |= {n for s in reach for n in graph.get(s, ())}
    return reach


@dataclass
class Escalation:
    limits: EscalationLimits
    graph: dict[int, set[int]]  # undirected service dependency graph
    node_of: dict[int, int]  # service -> edge node
    alarm_entry: bool = True
    round_entry: bool = True
    fixed_suspects: bool = False
    active: bool = False
    trigger: str = ""
    entered_ms: int = 0
    suspects: set[int] = field(default_factory=set)
    ranking: tuple[int, ...] = ()
    diagnosed: dict[int, int | None] = field(default_factory=dict)  # service -> fault class
    anomaly_seen: bool = False
    _stable: tuple[int | None, int] = (None, 0)
    _quiet: int = 0  # consecutive non-anomalous diagnoses
    _request_id: int = 0

    def _enter(self, trigger: str, suspects: set[int], now_ms: int) -> list[dict]:
        self.active, self.trigger, self.entered_ms = True, trigger, now_ms
        self.suspects, self.anomaly_seen, self._stable, self._quiet = set(suspects), False, (None, 0), 0
        return [{"event": "escalation_enter", "trigger": trigger, "suspects": sorted(suspects)}]

    def _exit(self, reason: str) -> list[dict]:
        self.active, self.suspects = False, set()
        return [{"event": "escalation_exit", "reason": reason}]

    def on_alarm(self, service: int, now_ms: int) -> list[dict]:
        if not self.alarm_entry:
            return [{"event": "alarm_ignored", "service": service, "reason": "switch"}]
        if service in self.diagnosed:
            return [{"event": "alarm_ignored", "service": service, "reason": "already diagnosed"}]
        if self.active:
            if service in self.suspects or self.fixed_suspects:
                return []
            self.suspects.add(service)
            return [{"event": "escalation_widen", "service": service, "reason": "alarm"}]
        return self._enter("alarm", {service}, now_ms)

    def on_verdict(self, verdict: Verdict, trigger: str, now_ms: int) -> list[dict]:
        """trigger: 'round' or 'escalation' (the diagnosis that produced the verdict)."""
        events: list[dict] = []
        if verdict.ranking:
            self.ranking = verdict.ranking
        if verdict.anomaly is False and self.diagnosed:
            events.append({"event": "diagnosed_cleared", "services": sorted(self.diagnosed)})
            self.diagnosed.clear()
        top = verdict.ranking[0] if verdict.ranking else None

        if not self.active:
            if self.round_entry and trigger == "round" and (verdict.anomaly or verdict.uncertain) \
                    and top is not None \
                    and self._new_fault(top, verdict):
                events += self._enter("round", {top}, now_ms)
            return events

        if now_ms - self.entered_ms >= 1000 * self.limits.max_duration_s:
            return events + self._exit("max_duration")
        if verdict.anomaly is False and self.trigger == "alarm" and not self.anomaly_seen:
            return events + self._exit("decoy")
        if verdict.anomaly is False:
            self._quiet += 1
            if self._quiet >= self.limits.stable_diagnoses:
                return events + self._exit("quiet")
        if verdict.anomaly:
            self._quiet = 0
        if verdict.anomaly and top is not None:
            self.anomaly_seen = True
            previous, count = self._stable
            self._stable = (top, count + 1 if top == previous else 1)
            if self._stable[1] >= self.limits.stable_diagnoses:
                self.diagnosed[top] = verdict.fault
                return events + self._exit("stable")
            if top not in self.suspects and not self.fixed_suspects:
                self.suspects.add(top)
                events.append({"event": "escalation_widen", "service": top, "reason": "ranking"})
        return events

    def _new_fault(self, service: int, verdict: Verdict) -> bool:
        """Not diagnosed, or diagnosed with another fault class (a new fault, not the persisting one)."""
        if service not in self.diagnosed:
            return True
        known = self.diagnosed[service]
        return verdict.anomaly is True and None not in (known, verdict.fault) and verdict.fault != known

    def on_tick(self, now_ms: int) -> list[dict]:
        """Timer check, so the duration limit holds even without verdicts."""
        if self.active and now_ms - self.entered_ms >= 1000 * self.limits.max_duration_s:
            return self._exit("max_duration")
        return []

    def requested_services(self) -> set[int]:
        return neighbourhood(self.graph, self.suspects, self.limits.neighbour_hops)

    def requests(self, now_ms: int) -> dict[int, tuple[int, tuple[WantedItem, ...]]]:
        """Per node: (request id, wanted items) for the latest window; empty when idle."""
        if not self.active or now_ms - self.entered_ms >= 1000 * self.limits.max_duration_s:
            return {}
        self._request_id += 1
        rank = {s: i for i, s in enumerate(self.ranking)}
        fallback = len(rank)
        per_node: dict[int, list[WantedItem]] = {}
        for service in sorted(self.requested_services()):
            if self.fixed_suspects:
                priority = 0 if service in self.suspects else 1  # anchor first, then neighbours
            else:
                priority = 0 if service in self.suspects and service not in rank else rank.get(service, fallback)
            for modality in MODALITIES:
                per_node.setdefault(self.node_of[service], []).append(
                    WantedItem(service, modality, min(priority, 255)))
        return {node: (self._request_id, tuple(sorted(items, key=lambda w: (w.priority, w.service, w.modality))))
                for node, items in per_node.items()}
