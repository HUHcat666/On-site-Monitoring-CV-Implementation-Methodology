"""Detection metrics with numpy only.

- evaluate(): AP per class and mAP50 / mAP50-95 (COCO-style, 101 recall points,
  greedy matching by score, IoU thresholds 0.50:0.05:0.95).
- box_consistency(): how well two models agree on the same images, used to
  check that the INT8 model still draws the boxes the FP32 model drew.

Numbers can differ slightly from other toolkits (interpolation details). Use
one evaluator for both sides of any comparison.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.50, 0.951, 0.05), 2)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) boxes in x1,y1,x2,y2."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO 101-point interpolated AP; unreachable recall levels count as 0."""
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    points = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, points, side="left")
    reached = points <= recall[-1] + 1e-12
    values = np.where(reached, mpre[np.minimum(idx, len(mpre) - 1)], 0.0)
    return float(values.mean())


def _match(pred_boxes: np.ndarray, gt_boxes: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """TP flags (n_pred, n_thr) for score-sorted predictions against one image's GT of one class."""
    tp = np.zeros((len(pred_boxes), len(thresholds)), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    ious = iou_matrix(pred_boxes, gt_boxes)
    for t, thr in enumerate(thresholds):
        taken = np.zeros(len(gt_boxes), dtype=bool)
        for i in range(len(pred_boxes)):
            candidates = np.where(~taken & (ious[i] >= thr))[0]
            if len(candidates):
                j = candidates[np.argmax(ious[i, candidates])]
                taken[j] = True
                tp[i, t] = True
    return tp


def evaluate(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray], class_ids: Iterable[int] | None = None,
             thresholds: np.ndarray = IOU_THRESHOLDS) -> dict:
    """Evaluate detections over a dataset.

    preds[i]: (N, 6) array x1, y1, x2, y2, score, cls for image i.
    gts[i]:   (M, 5) array cls, x1, y1, x2, y2 for image i.
    Classes without any ground truth are reported but left out of the means.
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    per_class: dict[int, dict] = {}
    seen = set(class_ids) if class_ids is not None else set()
    for p, g in zip(preds, gts):
        p = np.asarray(p, dtype=np.float64).reshape(-1, 6)
        g = np.asarray(g, dtype=np.float64).reshape(-1, 5)
        seen |= set(p[:, 5].astype(int).tolist()) | set(g[:, 0].astype(int).tolist())
        for c in set(p[:, 5].astype(int).tolist()) | set(g[:, 0].astype(int).tolist()):
            pc = p[p[:, 5] == c]
            pc = pc[np.argsort(-pc[:, 4], kind="stable")]
            gc = g[g[:, 0] == c][:, 1:5]
            acc = per_class.setdefault(c, {"scores": [], "tp": [], "n_gt": 0})
            acc["scores"].append(pc[:, 4])
            acc["tp"].append(_match(pc[:, :4], gc, thresholds))
            acc["n_gt"] += len(gc)
    report: dict[str, dict] = {}
    ap50s, ap_alls = [], []
    for c in sorted(seen):
        acc = per_class.get(c, {"scores": [], "tp": [], "n_gt": 0})
        n_gt = acc["n_gt"]
        scores = np.concatenate(acc["scores"]) if acc["scores"] else np.zeros(0)
        tp = np.concatenate(acc["tp"]) if acc["tp"] else np.zeros((0, len(thresholds)), dtype=bool)
        order = np.argsort(-scores, kind="stable")
        tp = tp[order]
        aps = []
        for t in range(len(thresholds)):
            if n_gt == 0:
                aps.append(0.0)
                continue
            ctp = np.cumsum(tp[:, t])
            cfp = np.cumsum(~tp[:, t])
            recall = ctp / n_gt
            precision = ctp / np.maximum(ctp + cfp, 1)
            aps.append(average_precision(recall, precision))
        entry = {"n_gt": int(n_gt), "n_pred": int(len(scores)),
                 "AP50": round(aps[0], 4), "AP50-95": round(float(np.mean(aps)), 4)}
        report[str(c)] = entry
        if n_gt > 0:
            ap50s.append(aps[0])
            ap_alls.append(float(np.mean(aps)))
    return {"mAP50": round(float(np.mean(ap50s)), 4) if ap50s else 0.0,
            "mAP50-95": round(float(np.mean(ap_alls)), 4) if ap_alls else 0.0,
            "per_class": report}


def box_consistency(dets_a: Sequence[np.ndarray], dets_b: Sequence[np.ndarray], iou_thr: float = 0.5,
                    conf: float = 0.25) -> float:
    """Symmetric agreement between two models on the same images.

    Boxes above `conf` are matched one-to-one within the same class at IoU >= iou_thr.
    Result = 2 x matched / (boxes_a + boxes_b): 1.0 means identical outputs.
    """
    matched = total = 0
    for a, b in zip(dets_a, dets_b):
        a = np.asarray(a, dtype=np.float64).reshape(-1, 6)
        b = np.asarray(b, dtype=np.float64).reshape(-1, 6)
        a = a[a[:, 4] >= conf]
        b = b[b[:, 4] >= conf]
        total += len(a) + len(b)
        for c in set(a[:, 5].astype(int).tolist()) & set(b[:, 5].astype(int).tolist()):
            ac = a[a[:, 5] == c]
            bc = b[b[:, 5] == c]
            ac = ac[np.argsort(-ac[:, 4], kind="stable")]
            matched += int(_match(ac[:, :4], bc[:, :4], np.array([iou_thr]))[:, 0].sum())
    return 1.0 if total == 0 else 2.0 * matched / total
