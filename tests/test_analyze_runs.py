"""Correct-diagnosis rule (first correct diagnosis after t_f, confirmed twice) and the counter check."""

from scripts.analyze_runs import check_counters, correct_diagnosis, counted_diagnoses


def diag(t_ms, top, anomaly=True, trigger="round", ref=0, window_end=None):
    return {"event": "diagnosis", "t_ms": t_ms, "top": [top], "anomaly": anomaly, "trigger": trigger, "ref": ref,
            "newest_window_end_ms": t_ms if window_end is None else window_end}


def test_diagnoses_in_time_order():
    events = [diag(30, 5, trigger="escalation", ref=2), diag(10, 5), {"event": "alarm_received", "t_ms": 15},
              diag(20, 5, trigger="escalation", ref=1)]
    assert [d["t_ms"] for d in counted_diagnoses(events)] == [10, 20, 30]


def test_correct_needs_two_following_agreeing_diagnoses():
    ds = [diag(0, 5), diag(10, 5), diag(20, 3), diag(30, 5), diag(40, 5, anomaly=True), diag(50, 5)]
    assert correct_diagnosis(ds, service=5, t_f_ms=5, timeout_ms=1000) == 30
    assert correct_diagnosis(ds, service=5, t_f_ms=5, timeout_ms=20) is None  # 30 is past t_f + timeout
    assert correct_diagnosis(ds[:5], service=5, t_f_ms=5, timeout_ms=1000) is None  # too few following
    healthy = [diag(t, 5, anomaly=False) for t in (10, 20, 30)]
    assert correct_diagnosis(healthy, service=5, t_f_ms=0, timeout_ms=1000) is None


def test_counter_check():
    events = [
        {"process": "edge0", "event": "reply_sent", "purpose": "routine", "bytes": 100, "items": [[3, 0, 8, 4], [3, 1, 8, 4]]},
        {"process": "edge0", "event": "alarm_sent", "bytes": 17},
        {"process": "edge0", "event": "stopped", "bytes_sent": 117, "encoder_runs": {"metrics/routine": 1, "logs/routine": 1}},
        {"process": "edge1", "event": "stopped", "bytes_sent": 5, "encoder_runs": {}},
    ]
    assert check_counters(events) == {"edge0": {"bytes": True, "encoder_runs": True},
                                      "edge1": {"bytes": False, "encoder_runs": True}}


def test_first_correct_diagnosis_needs_evidence_after_t_f():
    # diagnosed at 30 but on a window that ended at 0, before t_f = 5: does not count
    ds = [diag(30, 5, window_end=0), diag(40, 5), diag(50, 5), diag(60, 5)]
    assert correct_diagnosis(ds, service=5, t_f_ms=5, timeout_ms=1000) == 40
