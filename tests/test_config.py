import json
from pathlib import Path

import pytest

from distributed_ofm.config import BudgetProfile, CapacityDrop, DofmConfig, load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dofm.json"


def test_repository_config_loads():
    cfg = load_config(REPO_CONFIG)
    assert cfg.queue_order == ("alarm", "escalation", "routine")
    assert cfg.round_deadline_s == 0.5 * cfg.routine_interval_s
    assert cfg.buffer_s == max(cfg.routine_interval_s, cfg.escalation.lookback_s) + cfg.window_s


def test_capacity_drop_applies_only_inside_its_interval():
    budget = BudgetProfile(1000, CapacityDrop(start_s=100, depth=0.6, duration_s=50))
    assert [budget.rate_at(t) for t in (99, 100, 149, 150)] == [1000, 400, 400, 1000]


def test_unknown_keys_are_rejected(tmp_path):
    raw = json.loads(REPO_CONFIG.read_text())
    raw["escalation"]["typo"] = 1
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="typo"):
        load_config(path)


@pytest.mark.parametrize("change", [
    {"window_s": 0.5},
    {"edge_check_interval_s": 120},
    {"round_deadline_fraction": 0},
    {"queue_order": ("routine", "alarm")},
    {"budget": BudgetProfile(1000, CapacityDrop(0, 1.0, 10))},
    {"seeds": ()},
])
def test_invalid_settings_are_rejected(change):
    base = dict(window_s=60, edge_check_interval_s=15, routine_interval_s=60, budget=BudgetProfile(1000))
    with pytest.raises(ValueError):
        DofmConfig(**{**base, **change})
