"""Step 4 - does the rule layer point at the right worker? (still images, test split)

    python demo/04_rules_eval.py --work work

The dataset also labels missing equipment directly (no_helmet / no_vest boxes on
the visible body region). That allows two ways to raise the same alarm:

- rule layer:    the model only finds person / helmet / vest; the PPE rule pack
                 decides "this person has no helmet in the head region"
- direct class:  the model's own no_helmet / no_vest class, one alarm per box

Both are scored with the same yardstick on the test split:

- per alarm:  an alarm is correct when a ground-truth case (no_helmet / no_vest box)
              has its centre inside the region the alarm points at - the head or
              torso band of the flagged person, or the predicted box; one case per alarm
- per image:  the image raises the alarm exactly when it contains a ground-truth case

Still images, so no temporal voting: on video, k-of-n voting removes part of the
one-frame false alarms but cannot bring back a miss. Writes demo/results/rules_eval.json.
"""
from __future__ import annotations

import argparse

import _common as C
from sitecv.geometry import band, center, contains_point, overlap_ratio
from sitecv.rules import Detection, Frame, RuleEngine, load_pack

PACK = C.REPO / "configs" / "rules" / "ppe_demo.yaml"
CASES = {"no_helmet": "no_helmet", "no_vest": "no_vest"}  # rule id -> ground-truth class = direct class
DIRECT_CONF = 0.35  # same floor the rule pack uses for helmet / vest


def _match(regions: list, cases: list) -> int:
    """Greedy one-to-one: each case goes to the free region that covers most of it."""
    free = list(range(len(regions)))
    matched = 0
    for case in cases:
        inside = [i for i in free if contains_point(regions[i], center(case))]
        if inside:
            free.remove(max(inside, key=lambda i: overlap_ratio(case, regions[i])))
            matched += 1
    return matched


def _ratio(a: int, b: int):
    return round(a / b, 4) if b else None


def _score(tp: int, fp: int, fn: int) -> dict:
    return {"tp": tp, "fp": fp, "fn": fn, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    args = ap.parse_args()

    import openvino as ov

    work = C.work_dir(args.work)
    xml = work / "models" / "int8" / "model.xml"
    if not xml.exists():
        raise SystemExit("INT8 model not found - run demo/02_quantize.py first")
    names = C.class_names(work)
    pack = load_pack(PACK)
    engine = RuleEngine(pack, names)
    samples = C.load_samples(C.split_images(work, "test"))
    preds = C.run_model(ov.Core().compile_model(str(xml), "CPU"), samples, conf=0.1)

    tally = {rid: {m: {"alarm": [0, 0, 0], "image": [0, 0, 0]} for m in ("rule_layer", "direct_class")}
             for rid in CASES}
    n_cases = {rid: 0 for rid in CASES}
    n_images = {rid: 0 for rid in CASES}
    for s, det in zip(samples, preds):
        dets = [Detection(names[int(c)], float(sc), (x1, y1, x2, y2)) for x1, y1, x2, y2, sc, c in det.tolist()]
        hits = engine.hits(Frame("test", 0.0, s.width, s.height, dets))
        for rid, gt_name in CASES.items():
            cls = names.index(gt_name)
            cases = [tuple(g[1:]) for g in s.gt if int(g[0]) == cls]
            n_cases[rid] += len(cases)
            n_images[rid] += bool(cases)
            top, bottom = pack.rule(rid).params["checks"][0]["roi"]
            regions = {
                "rule_layer": [band(h.subject.box, top, bottom) for h in hits[rid]],
                "direct_class": [d.box for d in dets if d.label == gt_name and d.score >= DIRECT_CONF],
            }
            for method, found in regions.items():
                m = _match(found, cases)
                t = tally[rid][method]
                t["alarm"] = [t["alarm"][0] + m, t["alarm"][1] + len(found) - m, t["alarm"][2] + len(cases) - m]
                said, truth = bool(found), bool(cases)
                t["image"] = [t["image"][0] + (said and truth), t["image"][1] + (said and not truth),
                              t["image"][2] + (truth and not said)]

    results = {rid: {"ground_truth_cases": n_cases[rid], "images_with_cases": n_images[rid],
                     **{method: {"per_alarm": _score(*t["alarm"]), "per_image": _score(*t["image"])}
                        for method, t in tally[rid].items()}}
               for rid in CASES}
    report = {
        "model": "INT8 model from step 2 (OpenVINO, CPU)",
        "split": f"test ({len(samples)} images)",
        "rule_pack": f"configs/rules/{PACK.name} (example thresholds, still-image mode)",
        "direct_class_conf": DIRECT_CONF,
        "results": results,
        "note": ("Missing-PPE labels in this dataset only mark visible body regions; a person whose head is hidden "
                 "has neither helmet nor no_helmet, so a rule alarm on such a person counts as a false alarm."),
    }
    C.save_result("rules_eval.json", report)
    for rid, r in results.items():
        print(rid, {k: r[k]["per_alarm"] for k in ("rule_layer", "direct_class")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
