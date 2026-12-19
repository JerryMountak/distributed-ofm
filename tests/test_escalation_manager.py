"""Scripted escalation scenarios: entry, widening, exits, decoys, persisting faults."""

from distributed_ofm.cloud.escalation.manager import Escalation, Verdict, neighbourhood
from distributed_ofm.config import EscalationLimits
from distributed_ofm.protocol import Modality

GRAPH = {0: {1}, 1: {0, 2}, 2: {1}, 3: set()}
NODE_OF = {0: 0, 1: 0, 2: 1, 3: 1}
SICK = Verdict(True, (2, 0, 1, 3))
HEALTHY = Verdict(False, (0, 1, 2, 3))


def _escalation(**limits):
    return Escalation(EscalationLimits(**limits), GRAPH, NODE_OF)


def _events(events):
    return [e["event"] for e in events]


def test_healthy_rounds_never_escalate():
    esc = _escalation()
    for t in range(10):
        assert esc.on_verdict(HEALTHY, "round", 1000 * t) == []
    assert not esc.active and esc.requests(10_000) == {}


def test_alarm_entry_requests_suspect_and_neighbours_all_modalities():
    esc = _escalation()
    assert _events(esc.on_alarm(1, 0)) == ["escalation_enter"]
    assert esc.trigger == "alarm"
    requests = esc.requests(0)
    assert set(requests) == {0, 1}  # service 1 and neighbour 0 on node 0, neighbour 2 on node 1
    wanted = {(w.service, w.modality) for _, items in requests.values() for w in items}
    assert wanted == {(s, m) for s in (0, 1, 2) for m in Modality}
    assert all(w.priority == 0 for w in requests[0][1] if w.service == 1)  # alarming service first


def test_round_diagnosis_enters_without_alarm():
    esc = _escalation()
    assert _events(esc.on_verdict(SICK, "round", 0)) == ["escalation_enter"]
    assert (esc.trigger, esc.suspects) == ("round", {2})
    uncertain = _escalation()
    assert _events(uncertain.on_verdict(Verdict(False, (3, 0), uncertain=True), "round", 0)) == ["escalation_enter"]
    assert _escalation().on_verdict(SICK, "escalation", 0) == []  # only round diagnoses start one


def test_decoy_alarm_exits_on_healthy_verdict():
    esc = _escalation()
    esc.on_alarm(3, 0)
    assert _events(esc.on_verdict(HEALTHY, "escalation", 1000)) == ["escalation_exit"]
    assert not esc.active and not esc.diagnosed


def test_stable_diagnosis_exits_and_persisting_fault_does_not_reenter():
    esc = _escalation(stable_diagnoses=3)
    esc.on_alarm(2, 0)
    assert esc.on_verdict(SICK, "escalation", 1000) == []
    assert esc.on_verdict(SICK, "escalation", 2000) == []
    assert esc.on_verdict(SICK, "escalation", 3000) == [{"event": "escalation_exit", "reason": "stable"}]
    assert esc.diagnosed == {2: None}
    # the fault persists: neither its alarm nor a round diagnosis restarts the cycle
    assert _events(esc.on_alarm(2, 4000)) == ["alarm_ignored"]
    assert esc.on_verdict(SICK, "round", 5000) == []
    assert not esc.active
    # once a diagnosis says healthy, the service may enter again
    assert _events(esc.on_verdict(HEALTHY, "round", 6000)) == ["diagnosed_cleared"]
    assert _events(esc.on_alarm(2, 7000)) == ["escalation_enter"]



def test_another_fault_class_on_a_diagnosed_service_reenters():
    cpu, network = Verdict(True, (2, 0), fault=1), Verdict(True, (2, 0), fault=2)
    esc = _escalation(stable_diagnoses=1)
    esc.on_verdict(cpu, "round", 0)
    assert esc.on_verdict(cpu, "escalation", 1000) == [{"event": "escalation_exit", "reason": "stable"}]
    assert esc.diagnosed == {2: 1}
    assert esc.on_verdict(cpu, "round", 2000) == []  # same fault persists
    assert _events(esc.on_verdict(network, "round", 3000)) == ["escalation_enter"]  # a new fault


def test_new_top_service_widens_the_request():
    esc = _escalation()
    esc.on_alarm(0, 0)
    assert esc.requested_services() == {0, 1}
    events = esc.on_verdict(Verdict(True, (3, 0)), "escalation", 1000)
    assert events == [{"event": "escalation_widen", "service": 3, "reason": "ranking"}]
    assert esc.requested_services() == {0, 1, 3}
    assert esc.on_verdict(Verdict(True, (2, 3)), "escalation", 2000)[0]["service"] == 2  # top-1 changed again


def test_max_duration_ends_escalation_without_verdicts():
    esc = _escalation(max_duration_s=30)
    esc.on_alarm(1, 0)
    assert esc.on_tick(29_000) == []
    assert esc.on_tick(30_000) == [{"event": "escalation_exit", "reason": "max_duration"}]
    assert esc.requests(31_000) == {}


def test_quiet_exit_after_consecutive_non_anomalous_diagnoses():
    """Quiet exit: an uncertain round entry, or one early anomaly, must not hold the escalation open."""
    unsure = Verdict(False, (3, 0), uncertain=True)
    esc = _escalation(stable_diagnoses=3)
    esc.on_verdict(unsure, "round", 0)
    assert esc.on_verdict(unsure, "escalation", 1000) == []
    assert esc.on_verdict(HEALTHY, "escalation", 2000) == []
    assert esc.on_verdict(unsure, "escalation", 3000) == [{"event": "escalation_exit", "reason": "quiet"}]
    assert not esc.active and not esc.diagnosed

    esc = _escalation(stable_diagnoses=3)
    esc.on_verdict(SICK, "round", 0)
    esc.on_verdict(SICK, "escalation", 1000)  # an anomaly resets the count
    for t in (2000, 3000):
        assert esc.on_verdict(unsure, "escalation", t) == []
    esc.on_verdict(SICK, "escalation", 4000)
    for t in (5000, 6000):
        assert esc.on_verdict(unsure, "escalation", t) == []
    assert _events(esc.on_verdict(unsure, "escalation", 7000)) == ["escalation_exit"]

    esc = _escalation(stable_diagnoses=3)
    esc.on_verdict(SICK, "round", 0)
    assert all(esc.on_verdict(Verdict(None), "escalation", t) == [] for t in (1000, 2000, 3000))  # no verdict
    assert esc.active


def test_neighbourhood_hops():
    assert neighbourhood(GRAPH, {0}, 0) == {0}
    assert neighbourhood(GRAPH, {0}, 2) == {0, 1, 2}

