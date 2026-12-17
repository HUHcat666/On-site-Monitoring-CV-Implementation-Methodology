"""Hard-sample mining from video: which frames are worth a human's time.

Most frames are easy - every model agrees. The valuable ones are the frames
where independent pieces of evidence disagree. This module only does the
bookkeeping around those models, so any detector / segmenter / video tracker
can be plugged in:

1. fuse()                 combine per-source scores into one confidence
2. band()                 stable (>= 0.75) / uncertain (0.45-0.75) / low (< 0.45)
3. needs_video_check()    run the expensive video model only on uncertain windows
4. disagreement_reasons() why this frame is a hard sample
5. MiningLimiter          near-duplicate filter (pHash) and quotas, so hard
                          samples never flood the pool

The default weights are illustrative; the thresholds are the starting points
used in the write-up. Calibrate both on your own data.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .metrics import iou_matrix

DEFAULT_WEIGHTS: Mapping[str, float] = {"detector": 0.40, "mask_quality": 0.30, "concept": 0.20, "temporal": 0.10}
STABLE, LOW = 0.75, 0.45


@dataclass(frozen=True)
class Evidence:
    detector: float                 # open-vocabulary detector score (text prompt -> box)
    mask_quality: float             # segmenter's contour quality for that box
    concept: float | None = None    # video concept-tracking score; None when not run
    temporal: float = 0.0           # how stable the target is across nearby frames


def fuse(e: Evidence, weights: Mapping[str, float] = DEFAULT_WEIGHTS) -> float:
    """Weighted mean of the available evidence (missing sources are left out)."""
    parts = {"detector": e.detector, "mask_quality": e.mask_quality, "temporal": e.temporal}
    if e.concept is not None:
        parts["concept"] = e.concept
    total = sum(weights[k] for k in parts)
    return sum(weights[k] * v for k, v in parts.items()) / total if total else 0.0


def band(score: float, stable: float = STABLE, low: float = LOW) -> str:
    if score >= stable:
        return "stable"
    if score >= low:
        return "uncertain"
    return "low"


def needs_video_check(first_frame_score: float, stable: float = STABLE, low: float = LOW) -> bool:
    """Only uncertain windows pay for the slow video model."""
    return low <= first_frame_score < stable


def mismatch_ratio(teacher: np.ndarray, student: np.ndarray, iou_thr: float = 0.5) -> float:
    """Share of boxes the two models do not agree on (extra and missing both count).

    teacher / student: (N, 6) arrays x1, y1, x2, y2, score, cls.
    """
    teacher = np.asarray(teacher, dtype=np.float64).reshape(-1, 6)
    student = np.asarray(student, dtype=np.float64).reshape(-1, 6)
    total = len(teacher) + len(student)
    if total == 0:
        return 0.0
    matched = 0
    for c in set(teacher[:, 5].astype(int).tolist()) & set(student[:, 5].astype(int).tolist()):
        t = teacher[teacher[:, 5] == c][:, :4]
        s = student[student[:, 5] == c][:, :4]
        ious = iou_matrix(t, s)
        taken = np.zeros(len(s), dtype=bool)
        for i in range(len(t)):
            cand = np.where(~taken & (ious[i] >= iou_thr))[0]
            if len(cand):
                taken[cand[np.argmax(ious[i, cand])]] = True
                matched += 1
    return 1.0 - 2.0 * matched / total


@dataclass(frozen=True)
class DisagreementThresholds:
    model_gap: float = 0.45        # video concept score vs contour quality
    poor_mask: float = 0.35        # contour quality below this suggests occlusion
    mismatch: float = 0.35         # teacher vs deployed-model disagreement ratio
    dark: float = 40.0             # mean grey level
    bright: float = 220.0
    low_contrast: float = 18.0     # grey-level standard deviation
    tiny_box: float = 0.02         # target height / image height


def disagreement_reasons(e: Evidence, teacher: np.ndarray | None = None, student: np.ndarray | None = None,
                         gray: np.ndarray | None = None, target_height_ratio: float | None = None,
                         th: DisagreementThresholds = DisagreementThresholds()) -> list[str]:
    """Reasons that make this frame a hard sample (empty list = not hard)."""
    reasons = []
    fused = fuse(e)
    if e.concept is not None and abs(e.concept - e.mask_quality) >= th.model_gap:
        reasons.append("models_disagree")
    if e.concept is not None and e.concept >= STABLE and fused < STABLE:
        reasons.append("possible_miss")
    if e.mask_quality < th.poor_mask:
        reasons.append("poor_contour")
    if teacher is not None and student is not None and mismatch_ratio(teacher, student) >= th.mismatch:
        reasons.append("teacher_student_mismatch")
    if gray is not None:
        mean, std = float(np.mean(gray)), float(np.std(gray))
        if mean < th.dark:
            reasons.append("too_dark")
        elif mean > th.bright:
            reasons.append("too_bright")
        if std < th.low_contrast:
            reasons.append("low_contrast")
    if target_height_ratio is not None and target_height_ratio < th.tiny_box:
        reasons.append("tiny_target")
    return reasons


_DCT_CACHE: dict[int, np.ndarray] = {}


def _dct_matrix(n: int) -> np.ndarray:
    if n not in _DCT_CACHE:
        k = np.arange(n)[:, None]
        i = np.arange(n)[None, :]
        m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
        m[0] *= 1 / np.sqrt(2)
        _DCT_CACHE[n] = m * np.sqrt(2 / n)
    return _DCT_CACHE[n]


def phash(gray: np.ndarray, size: int = 32, keep: int = 8) -> int:
    """64-bit perceptual hash of a greyscale image (DCT low frequencies vs their median)."""
    g = np.asarray(gray, dtype=np.float64)
    if g.ndim == 3:
        g = g.mean(axis=2)
    rows = np.linspace(0, g.shape[0], size + 1).astype(int)
    cols = np.linspace(0, g.shape[1], size + 1).astype(int)
    small = np.array([[g[rows[r]:max(rows[r + 1], rows[r] + 1), cols[c]:max(cols[c + 1], cols[c] + 1)].mean()
                       for c in range(size)] for r in range(size)])
    d = _dct_matrix(size)
    coeffs = (d @ small @ d.T)[:keep, :keep].flatten()
    bits = coeffs > np.median(coeffs[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


@dataclass
class MiningLimiter:
    """Near-duplicate filter plus quotas: per segment, per hour, per day."""
    max_hamming: int = 6
    per_segment: int = 3
    per_hour: int = 20
    per_day: int = 60
    _hashes: deque = field(default_factory=lambda: deque(maxlen=500))
    _segment_counts: dict = field(default_factory=dict)
    _times: deque = field(default_factory=deque)

    def offer(self, image_hash: int, segment: str, now: float) -> tuple[bool, str]:
        """Decide whether a candidate frame enters the hard-sample pool."""
        while self._times and now - self._times[0] >= 86400:
            self._times.popleft()
        if any(hamming(image_hash, h) <= self.max_hamming for h in self._hashes):
            return False, "near_duplicate"
        if self._segment_counts.get(segment, 0) >= self.per_segment:
            return False, "segment_quota"
        if sum(1 for t in self._times if now - t < 3600) >= self.per_hour:
            return False, "hour_quota"
        if len(self._times) >= self.per_day:
            return False, "day_quota"
        self._hashes.append(image_hash)
        self._segment_counts[segment] = self._segment_counts.get(segment, 0) + 1
        self._times.append(now)
        return True, "accepted"


def group_near_duplicates(hashes: Sequence[int], max_hamming: int = 6) -> list[list[int]]:
    """Union-find over pHashes: indices of images that must stay in the same split."""
    parent = list(range(len(hashes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if hamming(hashes[i], hashes[j]) <= max_hamming:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(len(hashes)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])
