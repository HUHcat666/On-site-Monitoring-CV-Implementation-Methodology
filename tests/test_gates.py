import pytest

from sitecv.gates import NonRegressionThresholds, ReleaseThresholds, non_regression_gate, release_gate


def report(map5095, helmet=0.6, person=0.5):
    return {"mAP50-95": map5095, "per_class": {"helmet": {"AP50-95": helmet}, "Person": {"AP50-95": person}}}


@pytest.mark.parametrize("int8_map,verdict", [(0.58, "pass"), (0.56, "conditional"), (0.53, "fail")])
def test_release_gate_by_drop(int8_map, verdict):
    r = release_gate(report(0.60), report(int8_map), consistency=0.95)
    assert r.verdict == verdict
    assert r.passed == (verdict != "fail")


def test_release_gate_needs_consistent_boxes():
    r = release_gate(report(0.60), report(0.60), consistency=0.85)
    assert r.verdict == "fail" and "consistency" in r.reasons[0]


def test_release_gate_protects_the_classes_rules_depend_on():
    r = release_gate(report(0.60), report(0.60, helmet=0.2), consistency=0.95, critical_classes=["helmet", "Person"])
    assert r.verdict == "fail" and r.reasons == ("class helmet: AP50-95 0.200 < 0.3",)


def test_release_gate_missing_class_counts_as_zero():
    r = release_gate(report(0.60), report(0.60), consistency=0.95, critical_classes=["vest"])
    assert r.verdict == "fail"


def test_release_gate_custom_thresholds_and_dict():
    r = release_gate(report(0.60), report(0.56), consistency=0.95, th=ReleaseThresholds(pass_drop=0.05))
    assert r.to_dict() == {"verdict": "pass", "reasons": [], "figures": {"drop": 0.04, "consistency": 0.95}}


OLD = {"old_test": {"recall": 0.80, "mAP50": 0.85}, "site_bench": {"recall": 0.70, "mAP50": 0.75}}


def test_non_regression_pass():
    new = {"old_test": {"recall": 0.795, "mAP50": 0.86}, "site_bench": {"recall": 0.72, "mAP50": 0.76}}
    r = non_regression_gate(OLD, new, false_alarms=(20, 12), misses=(10, 5))
    assert r.verdict == "pass"
    assert r.figures["false_alarm_reduction"] == 0.4 and r.figures["miss_recovery"] == 0.5


def test_non_regression_blocks_a_recall_drop():
    new = {"old_test": {"recall": 0.78, "mAP50": 0.86}, "site_bench": {"recall": 0.72, "mAP50": 0.76}}
    r = non_regression_gate(OLD, new)
    assert r.verdict == "fail" and r.reasons == ("old_test: recall dropped 2.00 points",)


def test_non_regression_requires_the_feedback_to_be_fixed():
    same = {k: dict(v) for k, v in OLD.items()}
    r = non_regression_gate(OLD, same, false_alarms=(20, 16), misses=(10, 8))
    assert r.verdict == "fail" and len(r.reasons) == 2


def test_non_regression_every_frozen_set_must_be_evaluated():
    r = non_regression_gate(OLD, {"old_test": OLD["old_test"]})
    assert r.verdict == "fail" and "site_bench" in r.reasons[0]


def test_non_regression_nothing_to_fix_counts_as_fixed():
    r = non_regression_gate(OLD, OLD, false_alarms=(0, 0), misses=(0, 0),
                            th=NonRegressionThresholds(max_drop_points=0.5))
    assert r.verdict == "pass"
