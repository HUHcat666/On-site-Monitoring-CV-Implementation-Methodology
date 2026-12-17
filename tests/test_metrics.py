import numpy as np
import pytest

from sitecv.metrics import average_precision, box_consistency, evaluate, iou_matrix

GT = np.array([[0, 0, 0, 10, 10]], dtype=float)  # cls, x1, y1, x2, y2


def p(*rows):
    return np.array(rows, dtype=float).reshape(-1, 6)


def test_iou_matrix_shape_and_values():
    m = iou_matrix([[0, 0, 10, 10], [0, 0, 5, 10]], [[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]])
    assert m.shape == (2, 3)
    assert m[0, 0] == 1 and m[0, 1] == 0 and m[0, 2] == pytest.approx(1 / 3) and m[1, 0] == pytest.approx(0.5)
    assert iou_matrix(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)


def test_average_precision_101_points():
    assert average_precision(np.array([1.0]), np.array([1.0])) == pytest.approx(1.0)
    assert average_precision(np.array([0.5]), np.array([1.0])) == pytest.approx(51 / 101)
    assert average_precision(np.array([]), np.array([])) == 0.0


def test_perfect_detection():
    r = evaluate([p([0, 0, 10, 10, 0.9, 0])], [GT])
    assert r["mAP50"] == 1.0 and r["mAP50-95"] == 1.0
    assert r["per_class"]["0"] == {"n_gt": 1, "n_pred": 1, "AP50": 1.0, "AP50-95": 1.0}


def test_loose_box_loses_only_at_strict_thresholds():
    r = evaluate([p([0, 0, 10, 12, 0.9, 0])], [GT])  # IoU 0.833: hit up to 0.80, miss from 0.85
    assert r["mAP50"] == 1.0 and r["mAP50-95"] == pytest.approx(0.7)


def test_confident_false_alarm_halves_ap():
    r = evaluate([p([50, 50, 60, 60, 0.95, 0], [0, 0, 10, 10, 0.9, 0])], [GT])
    assert r["mAP50"] == pytest.approx(0.5)


def test_duplicate_box_is_a_false_positive():
    r = evaluate([p([0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0])], [GT])
    assert r["mAP50"] == 1.0  # the duplicate ranks below the true positive
    assert r["per_class"]["0"]["n_pred"] == 2


def test_missed_class_and_class_without_ground_truth():
    gts = [np.array([[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]], dtype=float)]
    r = evaluate([p([0, 0, 10, 10, 0.9, 0], [40, 40, 50, 50, 0.9, 3])], gts)
    assert r["per_class"]["1"]["AP50"] == 0.0           # missed: counts in the mean
    assert r["per_class"]["3"]["n_gt"] == 0             # no GT: reported, not averaged
    assert r["mAP50"] == pytest.approx(0.5)


def test_matching_is_per_image():
    preds = [p([0, 0, 10, 10, 0.9, 0]), p()]
    gts = [GT, GT]
    assert evaluate(preds, gts)["mAP50"] == pytest.approx(0.5, abs=0.01)


def test_requested_classes_appear_even_when_empty():
    r = evaluate([], [], class_ids=[0])
    assert r["per_class"]["0"]["n_gt"] == 0 and r["mAP50"] == 0.0


def test_box_consistency():
    a = [p([0, 0, 10, 10, 0.9, 0], [20, 20, 30, 30, 0.8, 1])]
    assert box_consistency(a, a) == 1.0
    assert box_consistency(a, [p([0, 0, 10, 10, 0.9, 0])]) == pytest.approx(2 / 3)
    assert box_consistency(a, [p([0, 0, 10, 10, 0.9, 0], [20, 20, 30, 30, 0.1, 1])]) == pytest.approx(2 / 3)
    assert box_consistency([p([0, 0, 10, 10, 0.9, 0])], [p([0, 0, 10, 10, 0.9, 1])]) == 0.0
    assert box_consistency([p()], [p()]) == 1.0
