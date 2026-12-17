import sys

import numpy as np
import pytest

from sitecv.infer import Letterbox, decode, letterbox, nms, read_names, to_input, unletterbox


def test_letterbox_keeps_aspect_ratio_and_pads_evenly():
    canvas, lb = letterbox(np.zeros((720, 1280, 3), np.uint8), 640)
    assert canvas.shape == (640, 640, 3)
    assert (lb.scale, lb.pad_x, lb.pad_y) == (0.5, 0, 140)
    assert canvas[0, 0, 0] == 114 and canvas[320, 320, 0] == 0


def test_letterbox_without_opencv(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)  # import cv2 -> ImportError: numpy fallback
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, 100:] = 255
    canvas, lb = letterbox(img, 64)
    assert canvas.shape == (64, 64, 3) and lb.pad_y == 16
    assert canvas[32, 10, 0] == 0 and canvas[32, 60, 0] == 255


def test_to_input_is_rgb_nchw_unit_range():
    canvas = np.zeros((4, 4, 3), np.uint8)
    canvas[..., 0] = 255  # blue in BGR
    x = to_input(canvas)
    assert x.shape == (1, 3, 4, 4) and x.dtype == np.float32
    assert x[0, 2].max() == 1.0 and x[0, 0].max() == 0.0


def test_unletterbox_round_trip_and_clipping():
    lb = Letterbox(0.5, 0, 140, 640)
    boxes = unletterbox(np.array([[50, 190, 150, 340], [600, 100, 700, 700]]), lb, 1280, 720)
    assert boxes[0].tolist() == [100, 100, 300, 400]
    assert boxes[1].tolist() == [1200, 0, 1280, 720]


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], dtype=float)
    assert nms(boxes, np.array([0.8, 0.9, 0.7]), 0.5).tolist() == [1, 2]


def test_decode_end_to_end_layout():
    out = np.array([[[50, 190, 150, 340, 0.9, 1], [0, 140, 10, 150, 0.1, 2]]], dtype=np.float32)
    det = decode(out, Letterbox(0.5, 0, 140, 640), 1280, 720)
    assert det.shape == (1, 6)
    assert det[0].tolist() == pytest.approx([100, 100, 300, 400, 0.9, 1])


def test_decode_raw_layout_with_class_aware_nms():
    anchors = np.array([
        [100, 100, 20, 20, 0.9, 0.0, 0.0],
        [101, 100, 20, 20, 0.8, 0.0, 0.0],   # same object, same class -> suppressed
        [101, 100, 20, 20, 0.0, 0.7, 0.0],   # same place, other class -> kept
        [300, 300, 20, 20, 0.1, 0.1, 0.1],   # below conf
    ], dtype=np.float32)
    det = decode(anchors.T[None], Letterbox(1.0, 0, 0, 640), 640, 640)
    assert det[:, 5].tolist() == [0, 1]
    assert det[0, :4].tolist() == pytest.approx([90, 90, 110, 110])


def test_decode_empty():
    det = decode(np.zeros((1, 7, 5), np.float32), Letterbox(1.0, 0, 0, 640), 640, 640)
    assert det.shape == (0, 6)


def test_read_names(tmp_path):
    xml = tmp_path / "model.xml"
    assert read_names(xml) is None
    (tmp_path / "metadata.yaml").write_text("names:\n  0: helmet\n  1: Person\n", encoding="utf-8")
    assert read_names(xml) == ["helmet", "Person"]
    (tmp_path / "metadata.yaml").write_text("names: [a, b]\n", encoding="utf-8")
    assert read_names(xml) == ["a", "b"]


def _tiny_model(ov):
    """A 32x32 'detector' that always returns the same two end-to-end rows."""
    try:
        import openvino.opset13 as ops
    except ImportError:
        ops = pytest.importorskip("openvino.runtime.opset13")
    image = ops.parameter([1, 3, 32, 32], np.float32, name="images")
    zero = ops.multiply(ops.reduce_sum(image, np.array([1, 2, 3]), keep_dims=False), np.float32(0))
    rows = ops.constant(np.array([[[4, 4, 12, 12, 0.9, 1], [0, 0, 1, 1, 0.1, 0]]], dtype=np.float32))
    return ov.Model([ops.add(rows, zero)], [image], "tiny")


def test_openvino_detector_end_to_end(tmp_path):
    ov = pytest.importorskip("openvino")
    from sitecv.infer import OpenVINODetector
    xml = tmp_path / "tiny.xml"
    ov.save_model(_tiny_model(ov), str(xml))
    (tmp_path / "metadata.yaml").write_text("names: {0: helmet, 1: Person}\n", encoding="utf-8")
    detector = OpenVINODetector(xml, device="CPU", cache_dir=tmp_path / "cache", threads=1)
    det = detector(np.zeros((64, 64, 3), np.uint8))
    assert detector.imgsz == 32
    assert det.shape == (1, 6) and det[0, :4].tolist() == pytest.approx([8, 8, 24, 24])
    assert detector.label(det[0, 5]) == "Person" and detector.label(7) == "7"


def test_head_ignored_scope_targets_the_last_block():
    ov = pytest.importorskip("openvino")
    pytest.importorskip("nncf")
    from sitecv.quantize import head_ignored_scope
    model = _tiny_model(ov)
    ops = list(model.get_ops())
    ops[1].set_friendly_name("/model.5/conv/Conv")
    ops[2].set_friendly_name("/model.23/dfl/Mul")
    scope = head_ignored_scope(model)
    assert scope.patterns and all("model.23" in p for p in scope.patterns)
    assert "Sigmoid" in scope.types
