import torch


def make_synthetic_batch(
    B: int,
    S: int,
    M: int,
    T: int,
    lag: int = 8,
    shift: float = 4.0,
    fault_width: int = 16,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
):
    """
    Synthetic smoke-test data: per-channel random walks, with a planted cross-service
    fault pattern in ~half the windows — an anomalous shift in one service's metric,
    followed `lag` steps later by a correlated shift in a metric of a different
    service, so recovering the label requires relating the two services.

    Returns:
        x:               (B, S, M, T)
        service_labels:  (B, S) long — 1 if this service participated in the fault
    """
    x = torch.randn(B, S, M, T, generator=generator, device=device).cumsum(dim=-1) * 0.1
    service_labels = torch.zeros(B, S, dtype=torch.long, device=device)

    is_fault = torch.rand(B, generator=generator, device=device) < 0.5
    max_start = max(T - lag - fault_width, 1)

    for b in range(B):
        if not is_fault[b] or S < 2:
            continue
        src, tgt = torch.randperm(S, generator=generator, device=device)[:2].tolist()
        t0 = torch.randint(0, max_start, (1,), generator=generator, device=device).item()

        x[b, src, 0, t0 : t0 + fault_width] += shift
        x[b, tgt, 0, t0 + lag : t0 + lag + fault_width] += shift

        service_labels[b, src] = 1
        service_labels[b, tgt] = 1

    return x, service_labels
