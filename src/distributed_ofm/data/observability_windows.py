"""Rebuild log and trace features for aligned metric windows."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from distributed_ofm.edge.data.extractors.stv import window_service_stats
from distributed_ofm.edge.data.loaders.eadro import EADROLoader
from distributed_ofm.edge.preprocessing.logs import BasicLogPreprocessor


def load_traces(loader: EADROLoader, episode_path: Path):
    source = episode_path / "spans.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"trace source is not a list: {source}")
    traces = []
    for row in data:
        trace = loader._parse_span_list(row.get("traceID"), row.get("spans", []), row.get("processes", {}))
        if trace is not None:
            traces.append(trace)
    return traces


def log_inputs(logs, bounds, services, max_messages):
    preprocessor = BasicLogPreprocessor()
    logs = {service: stream for service, stream in logs.items() if service in services}
    cells = []
    for row, (start, end) in enumerate(bounds.tolist()):
        texts = preprocessor.process_per_service(logs, start, end, max_messages=max_messages)
        cells.extend((row, services[service], text) for service, text in texts.items() if text)
    return cells


def encode_logs(cells, encoder, n_windows, n_services):
    width = encoder.model.get_embedding_dimension()
    if not isinstance(width, int) or width <= 0:
        raise ValueError("log encoder has no valid embedding width")
    result = torch.zeros((n_windows, n_services, width), dtype=torch.float32)
    texts = list(dict.fromkeys(text for _, _, text in cells))
    if texts:
        vectors = encoder.encode(texts).float().cpu()
        if vectors.shape != (len(texts), width) or not bool(torch.isfinite(vectors).all()):
            raise ValueError("log encoder returned invalid embeddings")
        indices = {text: index for index, text in enumerate(texts)}
        for row, service, text in cells:
            result[row, service] = vectors[indices[text]]
    return result


def episode_observability(loader, episode_path, bounds, services, max_messages, encoder):
    logs_path = episode_path / "logs.json"
    source = json.loads(logs_path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError(f"log source is not a mapping: {logs_path}")
    logs = loader._load_logs(str(episode_path))
    if set(logs) != set(source):
        raise ValueError(f"log loader failed to read services from {logs_path}")
    cells = log_inputs(logs, bounds, services, max_messages)
    log_nodes = encode_logs(cells, encoder, len(bounds), len(services))
    trace_stats = window_service_stats(load_traces(loader, episode_path), bounds.tolist())
    return log_nodes, trace_stats
