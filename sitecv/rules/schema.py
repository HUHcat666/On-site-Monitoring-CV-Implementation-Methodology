"""Rule pack schema: a YAML file becomes validated, immutable dataclasses.

A rule pack speaks in canonical label names ("person", "helmet"). The
`aliases` table maps them to whatever class names a particular model uses, so
swapping the model never means rewriting the rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from ..geometry import Box

LEVELS = ("red", "orange", "yellow")
KINDS = ("missing_ppe", "in_zone", "too_close", "present", "missing_nearby")
_SUBJECT_KINDS = {"missing_ppe", "in_zone", "too_close"}


class RulePackError(ValueError):
    """Raised when a rule pack is malformed."""


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box
    track_id: int | None = None

    def to_dict(self) -> dict:
        return {"label": self.label, "score": round(float(self.score), 4),
                "box": [round(float(v), 1) for v in self.box]}


@dataclass
class Frame:
    camera: str
    timestamp: float
    width: int
    height: int
    detections: list[Detection]
    # zone kind -> list of polygons [(x, y), ...] drawn for this camera
    zones: dict[str, list[list[tuple[float, float]]]] = field(default_factory=dict)


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    kind: str
    level: str
    subject: str | None
    params: Mapping[str, Any]
    conf: Mapping[str, float]
    vote: tuple[int, int]
    cooldown_s: float
    requires_labels: tuple[str, ...]
    norm_ref: str
    suppresses: tuple[str, ...]
    min_subject_height: float

    def min_score(self, label: str) -> float:
        return float(self.conf.get(label, self.conf.get("_default", 0.25)))

    def labels_used(self) -> tuple[str, ...]:
        p = self.params
        used: list[str] = [self.subject] if self.subject else []
        used += [c["item"] for c in p.get("checks", [])]
        for key in ("zone_labels", "hazards", "labels", "anchors", "required"):
            used += list(p.get(key, []))
        return tuple(dict.fromkeys(used))


@dataclass(frozen=True)
class RulePack:
    name: str
    description: str
    aliases: Mapping[str, tuple[str, ...]]
    rules: tuple[Rule, ...]

    def resolve(self, model_labels: Iterable[str]) -> dict[str, str]:
        """Map each model class name to a canonical name used by the rules."""
        model_labels = list(model_labels)
        mapping: dict[str, str] = {}
        for canonical, names in self.aliases.items():
            for name in names:
                if name in model_labels:
                    mapping[name] = canonical
        for name in model_labels:  # names that are already canonical pass through
            mapping.setdefault(name, name)
        return mapping

    def rule(self, rule_id: str) -> Rule:
        for r in self.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise RulePackError(msg)


def _validate_params(rid: str, kind: str, p: Mapping[str, Any]) -> None:
    if kind == "missing_ppe":
        checks = p.get("checks")
        _need(isinstance(checks, list) and checks, f"{rid}: missing_ppe needs params.checks")
        for c in checks:
            roi = c.get("roi")
            _need("item" in c and isinstance(roi, (list, tuple)) and len(roi) == 2
                  and 0.0 <= roi[0] < roi[1] <= 1.0, f"{rid}: each check needs item and roi [top, bottom] in 0..1")
    elif kind == "in_zone":
        _need(bool(p.get("zone_kind") or p.get("zone_labels")), f"{rid}: in_zone needs zone_kind or zone_labels")
    elif kind == "too_close":
        _need(bool(p.get("hazards")), f"{rid}: too_close needs params.hazards")
        _need(p.get("relation", "near") in ("near", "below"), f"{rid}: relation must be near or below")
    elif kind == "present":
        _need(bool(p.get("labels")), f"{rid}: present needs params.labels")
    elif kind == "missing_nearby":
        _need(bool(p.get("anchors")) and bool(p.get("required")), f"{rid}: missing_nearby needs anchors and required")
        _need(float(p.get("max_dist", 0)) > 0, f"{rid}: missing_nearby needs max_dist > 0 (fraction of the image diagonal)")


def parse_pack(data: Mapping[str, Any]) -> RulePack:
    _need(isinstance(data, Mapping), "rule pack must be a mapping")
    defaults = dict(data.get("defaults") or {})
    aliases = {str(k): tuple(v or ()) for k, v in (data.get("aliases") or {}).items()}
    rules: list[Rule] = []
    raw_rules = data.get("rules") or {}
    _need(isinstance(raw_rules, Mapping) and raw_rules, "rule pack needs at least one rule")
    for rid, raw in raw_rules.items():
        _need(isinstance(raw, Mapping), f"{rid}: rule must be a mapping")
        kind = raw.get("kind")
        level = raw.get("level")
        _need(kind in KINDS, f"{rid}: unknown kind {kind!r}")
        _need(level in LEVELS, f"{rid}: level must be one of {LEVELS}")
        _need(bool(raw.get("title")), f"{rid}: title is required")
        subject = raw.get("subject")
        if kind in _SUBJECT_KINDS:
            _need(bool(subject), f"{rid}: {kind} needs a subject label")
        params = dict(raw.get("params") or {})
        _validate_params(rid, kind, params)
        vote = tuple(raw.get("vote", defaults.get("vote", (1, 1))))
        _need(len(vote) == 2 and 1 <= int(vote[0]) <= int(vote[1]), f"{rid}: vote must be [k, n] with 1 <= k <= n")
        conf = dict(defaults.get("conf") or {})
        conf.update(raw.get("conf") or {})
        rule = Rule(
            id=str(rid), title=str(raw["title"]), kind=kind, level=level, subject=subject,
            params=params, conf=conf, vote=(int(vote[0]), int(vote[1])),
            cooldown_s=float(raw.get("cooldown_s", defaults.get("cooldown_s", 0.0))),
            requires_labels=(), norm_ref=str(raw.get("norm_ref", "")),
            suppresses=tuple(raw.get("suppresses") or ()),
            min_subject_height=float(raw.get("min_subject_height", defaults.get("min_subject_height", 0.0))),
        )
        explicit = raw.get("requires_labels")
        requires = tuple(explicit) if explicit else rule.labels_used()
        rules.append(Rule(**{**rule.__dict__, "requires_labels": requires}))
    ids = {r.id for r in rules}
    for r in rules:
        for s in r.suppresses:
            _need(s in ids, f"{r.id}: suppresses unknown rule {s!r}")
    return RulePack(name=str(data.get("pack", "unnamed")), description=str(data.get("description", "")),
                    aliases=aliases, rules=tuple(rules))


def load_pack(path: str | Path) -> RulePack:
    with open(path, encoding="utf-8") as fh:
        return parse_pack(yaml.safe_load(fh))
