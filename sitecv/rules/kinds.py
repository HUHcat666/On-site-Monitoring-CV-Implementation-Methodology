"""The five generic rule kinds.

Each kind looks at one frame and returns the hits it finds. Whether a hit
becomes an alert is decided later by temporal voting and cooldown.

    missing_ppe     a person lacks an item in a body region (head: helmet, torso: vest)
    in_zone         a person stands inside a drawn polygon or a detected area
    too_close       a person is near a hazard, or under a suspended load
    present         something that must never be there is seen (smoke, flame)
    missing_nearby  an anchor lacks a required item nearby (hot work without extinguisher)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from ..geometry import band, center, contains_point, foot_point, gap, is_below, overlap_ratio, point_in_polygon, relative_gap
from .schema import Detection, Frame, Rule


@dataclass(frozen=True)
class Hit:
    subject: Detection | None
    evidence: tuple[Detection, ...] = field(default_factory=tuple)
    note: str = ""

    def to_dict(self) -> dict:
        return {"subject": self.subject.to_dict() if self.subject else None,
                "evidence": [d.to_dict() for d in self.evidence], "note": self.note}


def _pick(dets: list[Detection], label: str, rule: Rule) -> list[Detection]:
    floor = rule.min_score(label)
    return [d for d in dets if d.label == label and d.score >= floor]


def _subjects(rule: Rule, frame: Frame, dets: list[Detection]) -> list[Detection]:
    out = []
    for d in _pick(dets, rule.subject or "", rule):
        h = d.box[3] - d.box[1]
        if frame.height <= 0 or h / frame.height >= rule.min_subject_height:
            out.append(d)
    return out


def missing_ppe(rule: Rule, frame: Frame, dets: list[Detection]) -> list[Hit]:
    p = rule.params
    min_overlap = float(p.get("min_overlap", 0.3))
    need_all = bool(p.get("require_all_missing", False))
    distractors = list(p.get("distractors", []))
    hits = []
    for person in _subjects(rule, frame, dets):
        missing = []
        for check in p["checks"]:
            roi = band(person.box, float(check["roi"][0]), float(check["roi"][1]))
            found = [d for d in _pick(dets, check["item"], rule)
                     if overlap_ratio(d.box, roi) >= min_overlap or contains_point(roi, center(d.box))]
            if not found:
                missing.append(check["item"])
        if missing and (not need_all or len(missing) == len(p["checks"])):
            head = band(person.box, *p["checks"][0]["roi"])
            look_alikes = tuple(d for label in distractors for d in _pick(dets, label, rule)
                                if overlap_ratio(d.box, head) >= min_overlap)
            hits.append(Hit(person, look_alikes, "missing: " + ", ".join(missing)))
    return hits


def in_zone(rule: Rule, frame: Frame, dets: list[Detection]) -> list[Hit]:
    p = rule.params
    polygons = frame.zones.get(p.get("zone_kind", ""), []) if p.get("zone_kind") else []
    areas = [d for label in p.get("zone_labels", []) for d in _pick(dets, label, rule)]
    hits = []
    for person in _subjects(rule, frame, dets):
        fp = foot_point(person.box)
        inside_areas = tuple(a for a in areas if contains_point(a.box, fp))
        if inside_areas or any(point_in_polygon(fp, poly) for poly in polygons):
            hits.append(Hit(person, inside_areas, "inside zone"))
    return hits


def too_close(rule: Rule, frame: Frame, dets: list[Detection]) -> list[Hit]:
    p = rule.params
    hazards = [d for label in p["hazards"] for d in _pick(dets, label, rule)]
    relation = p.get("relation", "near")
    max_gap = float(p.get("max_gap", 0.5))
    margin = float(p.get("side_margin", 0.0))
    hits = []
    for person in _subjects(rule, frame, dets):
        if relation == "below":
            close = tuple(h for h in hazards if is_below(person.box, h.box, margin))
        else:
            close = tuple(h for h in hazards if relative_gap(person.box, h.box) <= max_gap)
        if close:
            hits.append(Hit(person, close, relation))
    return hits


def present(rule: Rule, frame: Frame, dets: list[Detection]) -> list[Hit]:
    found = tuple(d for label in rule.params["labels"] for d in _pick(dets, label, rule))
    return [Hit(None, found, "present")] if found else []


def missing_nearby(rule: Rule, frame: Frame, dets: list[Detection]) -> list[Hit]:
    p = rule.params
    limit = float(p["max_dist"]) * math.hypot(frame.width, frame.height)
    required = [d for label in p["required"] for d in _pick(dets, label, rule)]
    hits = []
    for anchor in (d for label in p["anchors"] for d in _pick(dets, label, rule)):
        if not any(gap(anchor.box, r.box) <= limit for r in required):
            hits.append(Hit(None, (anchor,), "no " + "/".join(p["required"]) + " nearby"))
    return hits


KIND_FUNCS: dict[str, Callable[[Rule, Frame, list[Detection]], list[Hit]]] = {
    "missing_ppe": missing_ppe,
    "in_zone": in_zone,
    "too_close": too_close,
    "present": present,
    "missing_nearby": missing_nearby,
}
