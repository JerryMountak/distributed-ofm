from dataclasses import dataclass
from typing import Any

Timestamp = float


@dataclass
class MetricSeries:
    name: str
    points: list[tuple[Timestamp, float]]
    metadata: dict[str, Any]  # service, instance, etc.


@dataclass
class LogStream:
    """A stream of log messages.

    Entries are `(unix_seconds_or_None, message)` tuples.
    """

    entries: list[tuple[float | None, str]]
    metadata: dict[str, Any]


@dataclass
class FaultEvent:
    """
    Represents a ground-truth injected (or observed) fault.
    """

    fault_id: str
    service: str
    fault_type: str
    start_ts: float
    end_ts: float
    metadata: dict[str, Any] = None


@dataclass
class ObservabilitySample:
    """
    A dataset-agnostic observability unit.
    Can represent a window, a service slice, or an entire trace.
    """

    sample_id: str
    signals: dict[str, Any]
    faults: list[FaultEvent] | None
    metadata: dict[str, Any]


@dataclass
class Span:
    """Represents an individual span within a distributed trace.

    error: True for a Jaeger `error` tag (SN) or `http.status_code` >= 400 (TT).
    kind: the `span.kind` tag ("client", "server", ...), if any.
    peer: for a client span, the called service (host of `http.url`), if any.
    """

    span_id: str
    parent_id: str | None
    service: str
    start_ts: float
    duration: float
    name: str | None = None
    error: bool = False
    kind: str | None = None
    peer: str | None = None


@dataclass
class Trace:
    """A trace composed of a list of spans."""

    trace_id: str
    spans: list[Span]
    metadata: dict[str, Any] = None
