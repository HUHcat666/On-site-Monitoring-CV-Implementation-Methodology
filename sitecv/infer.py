"""OpenVINO inference for YOLO-style detectors on CPU or Intel integrated GPU.

Pre- and post-processing stay outside the model and are plain numpy, so the
FP32 and INT8 models are fed and read in exactly the same way:

    letterbox -> to_input -> model -> decode (scores, NMS when needed) -> original pixels

decode() understands both output layouts: end-to-end heads that already emit
(N, 6) boxes, and raw heads that emit (4 + classes, anchors) and need NMS.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int
    size: int


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    try:
        import cv2
        return cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    except ImportError:  # numpy fallback (nearest neighbour) keeps the core dependency-free
        rows = np.minimum((np.arange(height) * img.shape[0] / height).astype(int), img.shape[0] - 1)
        cols = np.minimum((np.arange(width) * img.shape[1] / width).astype(int), img.shape[1] - 1)
        return img[rows][:, cols]


def letterbox(img: np.ndarray, size: int = 640, color: int = 114) -> tuple[np.ndarray, Letterbox]:
    """Scale the long side to `size`, pad the short side evenly (keeps aspect ratio)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = _resize(img, nw, nh)
    return canvas, Letterbox(scale, left, top, size)


def to_input(canvas_bgr: np.ndarray) -> np.ndarray:
    """HWC BGR uint8 -> NCHW RGB float32 in 0..1."""
    return np.ascontiguousarray(canvas_bgr[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def unletterbox(boxes: np.ndarray, lb: Letterbox, width: int, height: int) -> np.ndarray:
    out = np.asarray(boxes, dtype=np.float64).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - lb.pad_x) / lb.scale
    out[:, [1, 3]] = (out[:, [1, 3]] - lb.pad_y) / lb.scale
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, height)
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy non-maximum suppression; returns kept indices, best first."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou < iou_thr]
    return np.array(keep, dtype=int)


def decode(output: np.ndarray, lb: Letterbox, width: int, height: int, conf: float = 0.25,
           iou: float = 0.7, max_det: int = 300) -> np.ndarray:
    """Model output -> (N, 6) array x1, y1, x2, y2, score, cls in original image pixels."""
    out = np.asarray(output, dtype=np.float32)
    if out.ndim == 3 and out.shape[-1] == 6:  # end-to-end head: boxes already final
        det = out[0].astype(np.float64)
        det = det[det[:, 4] >= conf]
    else:  # raw head: (1, 4 + nc, anchors) as cx, cy, w, h, class scores
        pred = out[0].T.astype(np.float64)
        scores = pred[:, 4:]
        cls = scores.argmax(axis=1)
        best = scores[np.arange(len(scores)), cls]
        mask = best >= conf
        cxcywh, best, cls = pred[mask, :4], best[mask], cls[mask]
        xyxy = np.column_stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                                cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2])
        offset = cls[:, None] * 4096.0  # class-aware NMS in one pass
        keep = nms(xyxy + offset, best, iou)
        det = np.column_stack([xyxy[keep], best[keep], cls[keep]]) if len(keep) else np.zeros((0, 6))
    det = det[np.argsort(-det[:, 4], kind="stable")][:max_det]
    if len(det):
        det[:, :4] = unletterbox(det[:, :4], lb, width, height)
    return det.reshape(-1, 6)


def read_names(model_xml: str | Path) -> list[str] | None:
    """Class names from the metadata.yaml that the Ultralytics exporter writes next to the IR."""
    meta = Path(model_xml).with_name("metadata.yaml")
    if not meta.exists():
        return None
    import yaml
    names = (yaml.safe_load(meta.read_text(encoding="utf-8")) or {}).get("names")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    return [str(n) for n in names] if names else None


class OpenVINODetector:
    """Compiled once, called per frame. device: 'CPU', 'GPU' (Intel) or 'AUTO'."""

    def __init__(self, model_xml: str | Path, device: str = "AUTO", hint: str = "LATENCY",
                 cache_dir: str | Path | None = None, threads: int | None = None,
                 names: Sequence[str] | None = None):
        import openvino as ov
        core = ov.Core()
        if cache_dir:
            core.set_property({"CACHE_DIR": str(cache_dir)})
        config: dict = {"PERFORMANCE_HINT": hint}
        if threads and device == "CPU":
            config["INFERENCE_NUM_THREADS"] = int(threads)
        model = core.read_model(str(model_xml))
        self.imgsz = int(model.inputs[0].get_partial_shape()[2].get_length())
        self.compiled = core.compile_model(model, device, config)
        self.request = self.compiled.create_infer_request()
        self.names = list(names) if names else read_names(model_xml)
        self.device = device

    def infer_tensor(self, tensor: np.ndarray) -> np.ndarray:
        self.request.infer({0: tensor})
        return self.request.get_output_tensor(0).data.copy()

    def __call__(self, img_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.7) -> np.ndarray:
        canvas, lb = letterbox(img_bgr, self.imgsz)
        out = self.infer_tensor(to_input(canvas))
        return decode(out, lb, img_bgr.shape[1], img_bgr.shape[0], conf=conf, iou=iou)

    def label(self, cls: float) -> str:
        i = int(cls)
        return self.names[i] if self.names and 0 <= i < len(self.names) else str(i)
