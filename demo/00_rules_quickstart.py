"""Step 0 - the rule layer in one second, no model and no images needed.

    python demo/00_rules_quickstart.py

Feeds a recorded detection sequence (examples/detections/ppe_sequence.json)
through the PPE demo rule pack and prints which alerts fire, and when.
"""
from __future__ import annotations

import json

import _common as C
from sitecv.rules import Detection, Frame, RuleEngine, load_pack

PACK = C.REPO / "configs" / "rules" / "ppe_demo.yaml"
SEQUENCE = C.REPO / "examples" / "detections" / "ppe_sequence.json"


def main() -> int:
    pack = load_pack(PACK)
    clip = json.loads(SEQUENCE.read_text(encoding="utf-8"))
    engine = RuleEngine(pack, model_labels=["Person", "helmet", "vest"])
    print(f"rule pack: {pack.name}; active rules: {[r['id'] for r in engine.describe()['active']]}")
    fired = []
    for f in clip["frames"]:
        frame = Frame(camera=clip["camera"], timestamp=f["t"], width=clip["width"], height=clip["height"],
                      detections=[Detection(d["label"], d["score"], tuple(d["box"])) for d in f["detections"]])
        for alert in engine.evaluate(frame):
            fired.append(alert)
            people = len(alert.hits)
            print(f"  t={alert.timestamp:5.1f}s  [{alert.level:6}] {alert.title}  ({people} person)")
    print(f"{len(clip['frames'])} frames -> {len(fired)} alerts")

    # A model that cannot see vests: the vest rules switch themselves off, with a reason.
    blind = RuleEngine(pack, model_labels=["Person", "helmet"])
    for rule_id, reason in blind.disabled.items():
        print(f"  disabled {rule_id}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
