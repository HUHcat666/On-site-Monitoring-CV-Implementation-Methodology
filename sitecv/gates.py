"""Two gates that decide whether a model may leave the factory.

release_gate       - after INT8 quantization: did we lose too much?
non_regression_gate - after retraining with field feedback: did the new model
                      get worse on what the old one already handled, and did it
                      actually fix the reported false alarms and misses?

Default numbers are the methodology's starting points; tune them per project.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass(frozen=True)
class GateResult:
    verdict: str  # "pass" | "conditional" | "fail"
    reasons: tuple[str, ...] = ()
    figures: Mapping[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.verdict != "fail"

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "reasons": list(self.reasons), "figures": dict(self.figures)}


@dataclass(frozen=True)
class ReleaseThresholds:
    pass_drop: float = 0.03         # test mAP50-95 drop that still passes cleanly
    conditional_drop: float = 0.05  # up to this: conditional pass (needs sign-off)
    min_consistency: float = 0.90   # INT8 vs FP32 box agreement on the same images
    min_class_ap: float = 0.30      # AP50-95 floor for the classes the rules depend on


def release_gate(fp32: Mapping, int8: Mapping, consistency: float, critical_classes: Sequence[str] = (),
                 th: ReleaseThresholds = ReleaseThresholds()) -> GateResult:
    """fp32 / int8 are evaluate() reports whose per_class keys are class names."""
    drop = float(fp32["mAP50-95"]) - float(int8["mAP50-95"])
    reasons: list[str] = []
    verdict = "pass"
    if drop > th.conditional_drop:
        verdict = "fail"
        reasons.append(f"mAP50-95 dropped {drop:.4f} > {th.conditional_drop}")
    elif drop > th.pass_drop:
        verdict = "conditional"
        reasons.append(f"mAP50-95 dropped {drop:.4f} (between {th.pass_drop} and {th.conditional_drop})")
    if consistency < th.min_consistency:
        verdict = "fail"
        reasons.append(f"box consistency {consistency:.3f} < {th.min_consistency}")
    for name in critical_classes:
        ap = float(int8.get("per_class", {}).get(name, {}).get("AP50-95", 0.0))
        if ap < th.min_class_ap:
            verdict = "fail"
            reasons.append(f"class {name}: AP50-95 {ap:.3f} < {th.min_class_ap}")
    return GateResult(verdict, tuple(reasons), {"drop": round(drop, 4), "consistency": round(consistency, 4)})


@dataclass(frozen=True)
class NonRegressionThresholds:
    max_drop_points: float = 1.0   # recall and mAP50 may drop at most 1 percentage point
    min_fp_reduction: float = 0.30  # on the false-alarm regression set
    min_fn_recovery: float = 0.30   # on the missed-detection regression set


def non_regression_gate(old: Mapping[str, Mapping[str, float]], new: Mapping[str, Mapping[str, float]],
                        false_alarms: tuple[int, int] | None = None, misses: tuple[int, int] | None = None,
                        th: NonRegressionThresholds = NonRegressionThresholds()) -> GateResult:
    """Compare the new model with the previous generation.

    old / new: {frozen_set_name: {"recall": r, "mAP50": m}} on the SAME frozen sets
    (the old test set, the site benchmark ...).
    false_alarms: (count with old model, count with new model) on the false-alarm set.
    misses:       (count with old model, count with new model) on the missed-detection set.
    """
    reasons: list[str] = []
    figures: dict[str, float] = {}
    for set_name, before in old.items():
        after = new.get(set_name)
        if after is None:
            reasons.append(f"{set_name}: new model was not evaluated on this frozen set")
            continue
        for metric in ("recall", "mAP50"):
            drop_points = (float(before[metric]) - float(after[metric])) * 100.0
            figures[f"{set_name}.{metric}.drop_points"] = round(drop_points, 2)
            if drop_points > th.max_drop_points:
                reasons.append(f"{set_name}: {metric} dropped {drop_points:.2f} points")
    if false_alarms is not None:
        before, after = false_alarms
        cut = 1.0 - after / before if before else 1.0
        figures["false_alarm_reduction"] = round(cut, 4)
        if cut < th.min_fp_reduction:
            reasons.append(f"false alarms reduced only {cut:.0%}")
    if misses is not None:
        before, after = misses
        recovered = 1.0 - after / before if before else 1.0
        figures["miss_recovery"] = round(recovered, 4)
        if recovered < th.min_fn_recovery:
            reasons.append(f"misses recovered only {recovered:.0%}")
    return GateResult("fail" if reasons else "pass", tuple(reasons), figures)
