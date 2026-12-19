import csv
import json
import os
import re
from datetime import UTC, datetime
from urllib.parse import urlparse

from distributed_ofm.edge.data.loaders.base import DatasetLoader
from distributed_ofm.edge.data.schemas import FaultEvent, LogStream, MetricSeries, ObservabilitySample, Span, Trace

TIMESTAMP_REGEX = r"(\[\d{4}-[A-Za-z]{3}-\d{2} \d{2}:\d{2}:\d{2}\.\d+\])|(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)"
TIMESTAMP_FORMATS = ("%Y-%b-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S.%f")


def extract_timestamp(text: str, source_tz_offset_hours: int = 8) -> float | None:
    """Extract timestamp from log message string.

    Args:
        text: Log message containing timestamp
        source_tz_offset_hours: Hours ahead of UTC (default 8 for UTC+8)

    Returns Unix timestamp (float) in UTC or None if no timestamp found.
    """
    if not isinstance(text, str):
        return None

    match = re.search(TIMESTAMP_REGEX, text)
    if not match:
        return None

    ts_str = match.group().strip("[]")
    for fmt in TIMESTAMP_FORMATS:
        try:
            dt_naive = datetime.strptime(ts_str, fmt)
            dt_utc = dt_naive.replace(tzinfo=UTC)
            return dt_utc.timestamp()
        except ValueError:
            continue
    return None


def _parse_metric_csv(path: str, service_name: str | None = None) -> list[MetricSeries]:
    """Parse a CSV metric file into a list of MetricSeries.

    Expects a 'timestamp' column (unix seconds) and one or more metric columns;
    returns one MetricSeries per metric column.
    """
    series_map: dict[str, list] = {}

    with open(path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        if "timestamp" not in reader.fieldnames:
            raise ValueError(f"CSV missing 'timestamp' column: {path}")

        metric_cols = [c for c in reader.fieldnames if c != "timestamp"]
        for col in metric_cols:
            series_map[col] = []

        for row in reader:
            try:
                ts = float(row["timestamp"])
            except Exception:
                continue

            for col in metric_cols:
                raw = row.get(col, "")
                if raw == "" or raw is None:
                    continue
                try:
                    val = float(raw)
                except Exception:
                    continue
                series_map[col].append((ts, val))

    basename = os.path.splitext(os.path.basename(path))[0]
    svc = service_name or basename

    result: list[MetricSeries] = []
    for name, points in series_map.items():
        result.append(MetricSeries(name=name, points=points, metadata={"service": svc, "source": os.path.basename(path)}))

    return result


class EADROLoader(DatasetLoader):
    """Loader for EADRO observability dataset.

    Log timestamps are converted from UTC+8 to UTC.
    """

    TIMEZONE_OFFSET_HOURS = 8

    # Fault-JSON container name -> canonical service name used by the other modalities.
    FAULT_SERVICE_ALIASES = {"nginx-thrift": "nginx-web-server"}

    def __init__(self, root_dir: str):
        self.root_dir = root_dir

    def load(self, faults: bool = False, load_logs: bool = True, load_traces: bool = True) -> list[ObservabilitySample]:
        """
        Args:
            load_logs:   parse logs.json per sample.
            load_traces: parse spans.json per sample (the slowest part of loading).
        """
        samples: list[ObservabilitySample] = []

        for dataset in os.listdir(self.root_dir):
            if faults:
                dataset_path = os.path.join(self.root_dir, dataset, "data")
            else:
                dataset_path = os.path.join(self.root_dir, dataset, "no fault")
            if not os.path.isdir(dataset_path):
                continue

            faults = self._load_faults(dataset_path)

            for sample in os.listdir(dataset_path):
                sample_path = os.path.join(dataset_path, sample)
                if not os.path.isdir(sample_path):
                    continue

                metrics = self._load_metrics(sample_path)

                logs = self._load_logs(sample_path) if load_logs else {}

                traces = self._load_traces(sample_path) if load_traces else []

                obs_sample = ObservabilitySample(
                    sample_id=f"{dataset}_{sample}",
                    signals={"metrics": metrics, "logs": logs, "traces": traces},
                    faults=faults,
                    metadata={"dataset": dataset, "sample": sample},
                )

                samples.append(obs_sample)

        return samples

    def _load_metrics(self, sample_path: str) -> list[MetricSeries]:
        """Load all metric CSV files from the metrics directory."""
        metrics: list[MetricSeries] = []
        metrics_dir = os.path.join(sample_path, "metrics")

        if not os.path.isdir(metrics_dir):
            return metrics

        for metric_file in os.listdir(metrics_dir):
            metric_path = os.path.join(metrics_dir, metric_file)
            if not os.path.isfile(metric_path):
                continue
            try:
                svc = os.path.splitext(metric_file)[0]
                series_list = _parse_metric_csv(metric_path, service_name=svc)
                metrics.extend(series_list)
            except Exception:
                continue

        return metrics

    def _load_logs(self, sample_path: str) -> dict[str, LogStream]:
        """Load logs from logs.json, extracting and adjusting timestamps."""
        logs = {}
        logs_path = os.path.join(sample_path, "logs.json")

        if not os.path.isfile(logs_path):
            return logs

        try:
            with open(logs_path, "r", encoding="utf-8") as lf:
                data = json.load(lf)
                if not isinstance(data, dict):
                    return logs

                for svc, items in data.items():
                    entries: list[tuple[float | None, str]] = []

                    for message in items:
                        ts = extract_timestamp(message)

                        if ts is not None:
                            ts = ts - self.TIMEZONE_OFFSET_HOURS * 3600

                        entries.append((ts, message))

                    logs[svc] = LogStream(
                        entries=entries,
                        metadata={"service": svc, "source": os.path.basename(logs_path)},
                    )
        except Exception:
            return {}

        return logs

    def _load_traces(self, sample_path: str) -> list[Trace]:
        """Load spans.json from EADRO sample directory and convert to Trace objects.

        The file may be either a mapping of trace_id -> spans, a list of span
        dicts (with `trace_id` fields), or newline-delimited JSON objects.
        """
        traces: list[Trace] = []
        spans_path = os.path.join(sample_path, "spans.json")

        if not os.path.isfile(spans_path):
            print("No spans.json found at:", spans_path)
            return traces

        try:
            with open(spans_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)

            for trace in data:
                tid = trace.get("traceID")
                spans_list = trace.get("spans", [])
                processes = trace.get("processes", {})
                parsed = self._parse_span_list(tid, spans_list, processes=processes)

                if parsed:
                    traces.append(parsed)

        except Exception as e:
            print(f"Error loading spans from {spans_path}: {e}")
            return []

        return traces

    def _parse_span_list(self, trace_id: str, spans_list: list[dict], processes: dict | None = None) -> Trace | None:
        spans: list[Span] = []
        for s in spans_list:
            sid = s.get("spanID")

            if sid is None:
                continue

            refs = s.get("references")
            if refs and refs[0].get("refType") == "CHILD_OF":
                pid = refs[0].get("spanID")
            else:
                pid = None

            start = int(s.get("startTime"))
            start = start - self.TIMEZONE_OFFSET_HOURS * 3600 * 1e6
            duration = int(s.get("duration", 0.0))

            process = s.get("processID")
            service = processes.get(process, {}).get("serviceName", "unknown") if processes else "unknown"

            name = s.get("operationName")

            # Error marker: explicit `error` tag (SN) or HTTP status >= 400 (TT).
            error = False
            kind = peer = None
            for t in s.get("tags") or []:
                k = t.get("key")
                if k == "span.kind":
                    kind = t.get("value")
                elif k == "http.url":
                    peer = urlparse(str(t.get("value"))).hostname
                if k == "error" and t.get("value"):
                    error = True
                elif k == "http.status_code":
                    try:
                        if int(t.get("value")) >= 400:
                            error = True
                    except (TypeError, ValueError):
                        pass

            spans.append(
                Span(
                    span_id=str(sid),
                    parent_id=pid,
                    service=service,
                    start_ts=start,
                    duration=duration,
                    name=name,
                    error=error,
                    kind=kind,
                    peer=peer if kind == "client" else None,
                )
            )

        if not spans:
            return None

        return Trace(trace_id=str(trace_id), spans=spans, metadata={"source": "eadro"})

    def _load_faults(self, path: str) -> list[FaultEvent]:
        faults: list[FaultEvent] = []

        if "TT Dataset" in path:
            delimiter = "_"
        else:
            delimiter = "-"

        for fname in os.listdir(path):
            if ".fault-" not in fname or not fname.endswith(".json"):
                continue

            fault_path = os.path.join(path, fname)

            try:
                with open(fault_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                continue

            for i, fault in enumerate(data.get("faults", [])):
                start = float(fault["start"])
                duration = float(fault.get("duration", 0.0))

                fault_name = fault["name"]
                parts = fault_name.split(delimiter)
                # Drop the prefix and the instance number.
                service_name = "-".join(parts[1:-1])
                # SN fault JSONs call the frontend "nginx-thrift"; every other
                # modality names it "nginx-web-server". Without the alias those
                # fault windows get no root-cause label.
                service_name = self.FAULT_SERVICE_ALIASES.get(service_name, service_name)

                faults.append(
                    FaultEvent(
                        fault_id=f"{fname}:{i}",
                        service=service_name,
                        fault_type=fault["fault"],
                        start_ts=start,
                        end_ts=start + duration,
                        metadata={
                            "source_file": fname,
                            "dataset_start": data.get("start"),
                        },
                    )
                )

        return faults
