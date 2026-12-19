"""Comparison switches: config flags on the same code path."""

import json

import pytest

from distributed_ofm.cloud.escalation.manager import Escalation, Verdict
from distributed_ofm.config import EscalationLimits, load_config
from distributed_ofm.edge.round_controller import allocate
from distributed_ofm.protocol import Modality

GRAPH = {0: {1}, 1: {0, 2}, 2: {1}, 3: set()}
NODE_OF = {0: 0, 1: 0, 2: 1, 3: 1}
SICK = Verdict(True, (2, 0, 1, 3), fault=1)


def _config(tmp_path, **switches):
    raw = json.loads(open("configs/dofm.json").read()) | switches
    path = tmp_path / "c.json"
    path.write_text(json.dumps(raw))
    return load_config(path)


def test_config_allows_one_switch_and_valid_levels(tmp_path):
    assert _config(tmp_path).switch is None
    cfg = _config(tmp_path, fixed_fidelity=[64, 8])
    assert (cfg.switch, cfg.edge_fixed_level) == ("fixed_fidelity", (64, 8))
    assert _config(tmp_path, periodic_full=True).edge_fixed_level == (256, 32)
    with pytest.raises(ValueError):
        _config(tmp_path, fixed_fidelity=[64, 8], fixed_suspects=True)
    with pytest.raises(ValueError):
        _config(tmp_path, fixed_fidelity=[60, 8])


def test_fixed_level_ignores_the_allowance():
    assert allocate(["a", "b"], 10, fixed=(256, 32)) == [("a", 256, 32), ("b", 256, 32)]
    assert allocate(["a", "b"], 10) == []  # the controller sends nothing that does not fit


def test_alarm_escalation_off_ignores_notices_but_rounds_still_enter():
    esc = Escalation(EscalationLimits(), GRAPH, NODE_OF, alarm_entry=False)
    assert esc.on_alarm(1, 0) == [{"event": "alarm_ignored", "service": 1, "reason": "switch"}]
    assert not esc.active
    assert [e["event"] for e in esc.on_verdict(SICK, "round", 1000)] == ["escalation_enter"]


def test_periodic_full_never_escalates():
    esc = Escalation(EscalationLimits(), GRAPH, NODE_OF, alarm_entry=False, round_entry=False)
    assert [e["event"] for e in esc.on_alarm(1, 0)] == ["alarm_ignored"]
    assert esc.on_verdict(SICK, "round", 1000) == [] and not esc.active


def test_fixed_suspects_requests_all_modalities_of_anchor_and_neighbours_and_never_widens():
    esc = Escalation(EscalationLimits(stable_diagnoses=5), GRAPH, NODE_OF, fixed_suspects=True)
    esc.on_alarm(1, 0)
    first = esc.requests(0)
    wanted = {(w.service, w.modality, w.priority) for _, items in first.values() for w in items}
    assert wanted == {(s, m, 0 if s == 1 else 1) for s in (0, 1, 2) for m in Modality}
    assert esc.on_verdict(Verdict(True, (3, 1)), "escalation", 1000) == []  # no widening to 3
    assert esc.on_alarm(3, 2000) == []
    later = esc.requests(15_000)
    assert {(w.service, w.modality) for _, items in later.values() for w in items} == \
        {(s, m) for s, m, _ in wanted}


def test_case_segment_starts_after_the_previous_fault_and_places_t_f_after_a_round():
    import pytest
    import torch

    from distributed_ofm.config import BudgetProfile, DofmConfig
    from distributed_ofm.runtime.main import case_segment

    starts = 1000.0 + 15 * torch.arange(200, dtype=torch.float64)
    cache = {"sample_idx": torch.zeros(200, dtype=torch.long), "window_bounds": torch.stack([starts, starts + 60], 1),
             "fault_types": ["normal", "cpu_load", "network"],
             "injections": [[{"start": 1003.5, "end": 1603.5, "type": "cpu_load", "root_service": 2},
                             {"start": 1718.0, "end": 2318.0, "type": "network_delay", "root_service": 3}]]}
    cfg = DofmConfig(window_s=60, edge_check_interval_s=15, routine_interval_s=60, budget=BudgetProfile(1000))
    case = case_segment(cache, 0, 1, cfg, 0, after_s=300)
    # previous fault ends at 603.5 s -> first window start 615 s; t_f at 103 s of run time
    assert (case["start_s"], case["duration_s"], case["offset_s"]) == (615.0, 403.0, 13.0)
    assert case["round_phase_ms"] == 30_000  # rounds at 30 + 60k s: the one at 90 s is 13 s before t_f
    assert case["diagnosed"] == {2: 1}  # the previous cpu_load fault counts as diagnosed
    assert case_segment(cache, 0, 1, cfg, 3)["round_phase_ms"] == 45_000  # offset 58 s
    with pytest.raises(ValueError):
        case_segment(cache, 0, 1, cfg, 4)  # offset 73 s is not within Tr
    with pytest.raises(ValueError):
        case_segment(cache, 0, 0, cfg)  # first injection: no lead-in


def test_case_offsets_spread_over_longer_routine_intervals():
    import pytest
    import torch

    from distributed_ofm.config import BudgetProfile, DofmConfig
    from distributed_ofm.runtime.main import case_segment

    starts = 1000.0 + 15 * torch.arange(200, dtype=torch.float64)
    cache = {"sample_idx": torch.zeros(200, dtype=torch.long), "window_bounds": torch.stack([starts, starts + 60], 1),
             "fault_types": ["normal", "cpu_load", "network"],
             "injections": [[{"start": 1003.5, "end": 1603.5, "type": "cpu_load", "root_service": 2},
                             {"start": 1718.0, "end": 2318.0, "type": "network_delay", "root_service": 3}]]}
    cfg = lambda tr: DofmConfig(window_s=60, edge_check_interval_s=15, routine_interval_s=tr,  # noqa: E731
                                budget=BudgetProfile(1000))
    assert [case_segment(cache, 0, 1, cfg(240), k)["offset_s"] for k in range(4)] == [13.0, 73.0, 133.0, 193.0]
    assert case_segment(cache, 0, 1, cfg(120), 3)["offset_s"] == 103.0
    assert case_segment(cache, 0, 1, cfg(15), 0)["round_phase_ms"] == 0  # rounds every 15 s, t_f 13 s after one
    with pytest.raises(ValueError):
        case_segment(cache, 0, 1, cfg(15), 1)


def test_level_cap_limits_the_controller_and_partial_rounds_keep_priority_order():
    from distributed_ofm.edge.round_controller import REPLY_BASE, allocate
    from distributed_ofm.protocol.messages import item_wire_size

    wanted = list(range(10))
    assert {(n, b) for _, n, b in allocate(wanted, 100_000)} == {(256, 32)}
    assert {(n, b) for _, n, b in allocate(wanted, 100_000, cap=(8, 2))} == {(8, 2)}
    partial = allocate(wanted, REPLY_BASE + 4 * item_wire_size(8, 2), cap=(8, 2))
    assert [item for item, _, _ in partial] == wanted[:4]  # the first items in priority order
