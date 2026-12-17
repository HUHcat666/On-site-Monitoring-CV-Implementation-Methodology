"""Rule engine: detections in, hazard alerts out.

    model   -> "what is in the picture and where"   (person, helmet, load ...)
    engine  -> "is that a hazard right now"          (no helmet, person under load ...)

Rules whose labels the model cannot produce are switched off at start-up with
a reason, instead of silently never firing.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from .kinds import KIND_FUNCS, Hit
from .schema import Detection, Frame, Rule, RulePack
from .voting import Voter


@dataclass(frozen=True)
class Alert:
    rule_id: str
    title: str
    level: str
    camera: str
    timestamp: float
    norm_ref: str
    hits: tuple[Hit, ...]

    def to_dict(self) -> dict:
        return {"rule_id": self.rule_id, "title": self.title, "level": self.level, "camera": self.camera,
                "timestamp": self.timestamp, "norm_ref": self.norm_ref, "hits": [h.to_dict() for h in self.hits]}


class RuleEngine:
    def __init__(self, pack: RulePack, model_labels: Iterable[str]):
        self.pack = pack
        self.to_canonical = pack.resolve(model_labels)
        available = set(self.to_canonical.values())
        self.active: list[Rule] = []
        self.disabled: dict[str, str] = {}
        for rule in pack.rules:
            missing = [label for label in rule.requires_labels if label not in available]
            if missing:
                self.disabled[rule.id] = "model has no class for: " + ", ".join(missing)
            else:
                self.active.append(rule)
        self.voter = Voter()

    def canonicalise(self, detections: Iterable[Detection]) -> list[Detection]:
        out = []
        for d in detections:
            name = self.to_canonical.get(d.label)
            if name is not None:
                out.append(d if name == d.label else replace(d, label=name))
        return out

    def hits(self, frame: Frame) -> dict[str, list[Hit]]:
        """Per-rule hits for one frame, before voting (useful for still images and evaluation)."""
        dets = self.canonicalise(frame.detections)
        return {rule.id: KIND_FUNCS[rule.kind](rule, frame, dets) for rule in self.active}

    def evaluate(self, frame: Frame, still_image: bool = False) -> list[Alert]:
        """Alerts that fire on this frame.

        still_image=True skips voting and cooldown (single photos, offline evaluation).
        """
        fired: list[Alert] = []
        dets = self.canonicalise(frame.detections)
        for rule in self.active:
            found = KIND_FUNCS[rule.kind](rule, frame, dets)
            if still_image:
                go = bool(found)
            else:
                k, n = rule.vote
                go = self.voter.update((frame.camera, rule.id), bool(found), k, n, frame.timestamp, rule.cooldown_s)
            if go:
                fired.append(Alert(rule.id, rule.title, rule.level, frame.camera, frame.timestamp,
                                   rule.norm_ref, tuple(found)))
        suppressed = {s for a in fired for s in self.pack.rule(a.rule_id).suppresses}
        return [a for a in fired if a.rule_id not in suppressed]

    def describe(self) -> dict:
        return {"pack": self.pack.name,
                "active": [{"id": r.id, "title": r.title, "level": r.level, "vote": list(r.vote)} for r in self.active],
                "disabled": dict(self.disabled)}
