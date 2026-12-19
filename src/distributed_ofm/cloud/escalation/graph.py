"""Service dependency graph from training-split trace paths.

Services that never appear in a training trace have no neighbours.
"""

from __future__ import annotations


def dependency_graph(cache: dict, split: str = "train") -> dict[int, set[int]]:
    """Undirected graph over service indices: two services are neighbours if one
    calls the other in any trace path of a `split` episode."""
    episodes = set(cache["split_episodes"][split])
    vocab = cache["service_vocab"]
    graph: dict[int, set[int]] = {i: set() for i in vocab.values()}
    for row, stats in enumerate(cache["sparse_trace_stats"]):
        if int(cache["sample_idx"][row]) not in episodes:
            continue
        for _, path in stats:
            hops = [vocab[name] for name in path.split(">") if name in vocab]
            for a, b in zip(hops, hops[1:]):
                if a != b:
                    graph[a].add(b)
                    graph[b].add(a)
    return graph
