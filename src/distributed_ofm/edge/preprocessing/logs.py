import re
from abc import ABC, abstractmethod

from distributed_ofm.edge.data.schemas import LogStream


class LogPreprocessor(ABC):
    @abstractmethod
    def process(self, logs: LogStream, window_start: float, window_end: float) -> str:
        pass


class BasicLogPreprocessor(LogPreprocessor):
    """
    Dataset-agnostic log preprocessor:
    - replaces timestamps with [T]
    - replaces numbers with <NUM>
    - replaces IDs (hex or long numbers) with <ID>
    - normalizes severity levels
    - concatenates messages per window

    Additionally provides split_into_windows(...) to slice logs into sliding windows
    using timestamps already extracted by the loader.
    """

    TIMESTAMP_REGEX = r"(\[\d{4}-[A-Za-z]{3}-\d{2} \d{2}:\d{2}:\d{2}\.\d+\])|(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)"
    NUM_REGEX = r"\b\d{5,}\b"
    HEX_ID_REGEX = r"\b0x[a-fA-F0-9]+\b"
    SEVERITY_REGEX = r"<error>|<warning>|INFO|WARN|ERROR"

    def split_into_windows(
        self, logs: LogStream | dict[str, LogStream], window_size: float, stride: float
    ) -> list[tuple[float, float, LogStream]]:
        """
        Split logs into sliding windows based on timestamps.

        Args:
            logs: Either a single LogStream or dict mapping service_name -> LogStream
            window_size: Window duration in seconds
            stride: Step size in seconds between windows

        Returns:
            List of (window_start, window_end, LogStream) tuples
        """
        timestamped_entries = []

        if isinstance(logs, dict):
            for svc, log_stream in logs.items():
                entries = log_stream.entries if hasattr(log_stream, "entries") else log_stream.get("entries", [])
                for entry in entries:
                    ts, text = self._parse_entry(entry)
                    if ts is not None:
                        timestamped_entries.append((ts, text, svc))
            base_metadata = {}
        else:
            entries = logs.entries if hasattr(logs, "entries") else logs.get("entries", [])
            for entry in entries:
                ts, text = self._parse_entry(entry)
                if ts is not None:
                    timestamped_entries.append((ts, text, None))
            base_metadata = logs.metadata if hasattr(logs, "metadata") else logs.get("metadata", {})

        if not timestamped_entries:
            return []

        timestamps = [ts for ts, _, _ in timestamped_entries]
        t_min, t_max = min(timestamps), max(timestamps)

        windows = []
        t = t_min

        while t + window_size <= t_max:
            window_entries = [(ts, text) for ts, text, _ in timestamped_entries if t <= ts < t + window_size]

            if window_entries:
                services = list({svc for ts, _, svc in timestamped_entries if t <= ts < t + window_size and svc is not None})

                metadata = dict(base_metadata)
                if services:
                    metadata.setdefault("services", services)

                windows.append((t, t + window_size, LogStream(entries=window_entries, metadata=metadata)))

            t += stride

        return windows

    def process(self, logs: LogStream, window_start: float, window_end: float) -> str:
        """
        Process logs within a time window into a templated string.

        Args:
            logs: LogStream or list of LogStreams
            window_start: Start of time window (Unix timestamp)
            window_end: End of time window (Unix timestamp)

        Returns:
            Concatenated, templated log messages separated by [SEP]
        """
        processed_messages = []

        if isinstance(logs, list):
            entries = []
            for log_stream in logs:
                e = log_stream.entries if hasattr(log_stream, "entries") else log_stream.get("entries", [])
                entries.extend(e)
        else:
            entries = logs.entries if hasattr(logs, "entries") else logs.get("entries", [])

        for entry in entries:
            ts, text = self._parse_entry(entry)

            if ts is None or not (window_start <= ts < window_end):
                continue

            templated = self.template_message(text)
            processed_messages.append(templated)

        return " [SEP] ".join(processed_messages)

    def _deduplicate(self, messages, timestamps):
        seen = {}
        result = []
        for ts, msg in zip(timestamps, messages):
            if msg not in seen:
                seen[msg] = 0
                result.append((ts, msg))
            seen[msg] += 1

        return [(ts, f"[x{seen[m]}] {m}" if seen[m] > 1 else m) for ts, m in result]

    def _select_messages(self, messages, timestamps, max_messages):
        errors = [
            (ts, m)
            for ts, m in zip(timestamps, messages)
            if any(s in m.lower() for s in ["error", "warn", "exception", "fatal"])
        ]
        infos = [(ts, m) for ts, m in zip(timestamps, messages) if (ts, m) not in errors]

        selected = errors[-max_messages:]
        remaining = max_messages - len(selected)

        if remaining > 0:
            step = max(1, len(infos) // remaining)
            selected += infos[::step][:remaining]

        return [m for _, m in sorted(selected, key=lambda x: x[0])]

    def process_per_service(
        self,
        logs: dict[str, LogStream],
        window_start: float,
        window_end: float,
        max_messages: int = 20,
        keep_service_in_context: bool = True,
    ) -> dict[str, str]:
        """Produce one templated text blob per service for a time window.

        Args:
            logs: Mapping of service_name -> LogStream
            window_start: window start timestamp (inclusive)
            window_end: window end timestamp (exclusive)
            max_messages: keep only the last N messages per service to fit context
            keep_service_in_context: if True, prefix messages with the service name

        Returns:
            Dict mapping service_name -> concatenated templated messages
        """
        service_texts = {}

        for service_name, log_stream in logs.items():
            entries = log_stream.entries if hasattr(log_stream, "entries") else []

            parsed = []
            for entry in entries:
                ts, text = self._parse_entry(entry)
                if ts is not None and window_start <= ts < window_end:
                    parsed.append((ts, self.template_message(text)))

            if not parsed:
                continue

            timestamps, messages = zip(*parsed)

            # Deduplicate, then severity-weighted sample to fit the context.
            deduped_ts, deduped_msgs = zip(*self._deduplicate(messages, timestamps))

            selected = self._select_messages(list(deduped_msgs), list(deduped_ts), max_messages)

            if keep_service_in_context:
                selected = [f"[{service_name}] {m}" for m in selected]

            service_texts[service_name] = " [SEP] ".join(selected)

        return service_texts

    def _parse_entry(self, entry) -> tuple[float, str]:
        """Parse a log entry into (timestamp, text) tuple.

        Handles entries that are:
        - (timestamp, text) tuples (from loader)
        - plain strings (fallback)
        """
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            ts = float(entry[0]) if isinstance(entry[0], (int, float)) else None
            text = entry[1]
        elif isinstance(entry, str):
            ts = None
            text = entry
        else:
            ts = None
            text = str(entry)

        return ts, text

    def template_message(self, text: str) -> str:
        """Apply regex-based templating to a log message."""
        text = re.sub(self.TIMESTAMP_REGEX, "[T]", text)

        text = re.sub(self.SEVERITY_REGEX, lambda m: m.group().lower(), text)

        text = re.sub(self.HEX_ID_REGEX, "<ID>", text)

        text = re.sub(self.NUM_REGEX, "<NUM>", text)

        text = re.sub(r"\s+", " ", text).strip()

        return text
