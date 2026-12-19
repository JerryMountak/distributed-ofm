"""Experiment definitions (configs/experiments.json): every arm builds a valid config, settings
placeholders resolve once chosen, and an experiment whose setting is unset skips those arms."""

import json

from distributed_ofm.config import load_config
from scripts import run_experiment as rx


def _plan(tmp_path, monkeypatch, reference_tr_s):
    raw = json.loads(rx.EXPERIMENTS.read_text())
    raw["settings"]["reference_tr_s"] = reference_tr_s
    (tmp_path / "experiments.json").write_text(json.dumps(raw))
    monkeypatch.setattr(rx, "EXPERIMENTS", tmp_path / "experiments.json")
    monkeypatch.setattr(rx, "ARMS", tmp_path / "arms")
    return rx.load_plan()


def test_every_arm_builds_a_valid_config(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, 30)
    for name in plan["experiments"]:
        arms = rx.experiment_arms(plan, name)
        assert len(arms) == len(plan["experiments"][name]["arms"]) == len(set(arms))
        for arm in arms:
            path, options = rx.arm_config(plan, arm)
            cfg = load_config(path)
            assert cfg.live_items == bool(options.get("live"))
            if arm.startswith("periodic"):
                assert cfg.switch == "periodic_full"
                assert cfg.routine_interval_s == (30 if "tr30" in arm else int(arm.split("_tr")[1].split("_")[0]))
            if "_limited" in arm:
                assert cfg.budget.rate_bytes_per_s == 20
            if arm.startswith("noalarm"):
                assert cfg.switch == "alarm_escalation_off"


def test_a_setting_equal_to_an_existing_arm_reuses_it(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, 15)
    assert "periodic_ample_tr15" in rx.experiment_arms(plan, "exp5_overall")
    path, _ = rx.arm_config(plan, "periodic_limited_tr15_live")
    assert load_config(path).routine_interval_s == 15


def test_arms_with_an_unset_setting_are_skipped(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, None)
    arms = rx.experiment_arms(plan, "exp5_overall")
    assert arms == ["full_ample", "full_limited", "full_ample_live", "full_limited_live"]
