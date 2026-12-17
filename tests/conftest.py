from pathlib import Path

import pytest

from sitecv.rules import Detection, Frame, parse_pack

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root() -> Path:
    return ROOT


def make_rule(rule_id: str = "r", **fields):
    """Build a one-rule pack and return its rule (defaults: no voting, conf 0.3)."""
    data = {"pack": "t", "defaults": {"conf": {"_default": 0.3}}, "rules": {rule_id: {"title": rule_id, "level": "orange", **fields}}}
    return parse_pack(data).rules[0]


def det(label, box, score=0.9):
    return Detection(label, score, tuple(box))


def frame(dets, zones=None, t=0.0, camera="c1", width=1000, height=1000):
    return Frame(camera=camera, timestamp=t, width=width, height=height, detections=list(dets), zones=zones or {})
