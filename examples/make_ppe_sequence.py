"""Write examples/detections/ppe_sequence.json: a synthetic 20-second clip at 2 FPS.

No images: only what a detector would output (label, score, box). The story:

  0.0 - 4.5 s   worker A wears helmet and vest                      -> nothing
  5.5 s         helmet missed for one frame (motion blur)           -> nothing (flicker)
  6.5 - 14.5 s  worker A takes the helmet off (detector agrees 14/17) -> one orange alert
  15.0 - 19.5 s worker B walks in with neither helmet nor vest      -> one red alert,
                                                                       which covers the orange ones
Labels are the demo model's class names (Person, helmet, vest); the rule pack's
aliases map them to person / helmet / vest.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "detections" / "ppe_sequence.json"
WORKER_A = [400, 200, 520, 560]
HELMET_A = [430, 195, 490, 245]
VEST_A = [410, 300, 510, 430]
WORKER_B = [800, 220, 900, 520]


def det(label: str, score: float, box: list[int]) -> dict:
    return {"label": label, "score": score, "box": box}


def frame_detections(i: int) -> list[dict]:
    dets = [det("Person", 0.91, WORKER_A), det("vest", 0.82, VEST_A)]
    helmet_seen = i < 10 or (i not in (11,) and i < 13) or i in (16, 21, 26)
    if i >= 30:
        helmet_seen = False
    if helmet_seen:
        dets.append(det("helmet", 0.88, HELMET_A))
    if i >= 30:
        dets.append(det("Person", 0.87, WORKER_B))
    return dets


def main() -> None:
    frames = [{"t": round(i * 0.5, 1), "detections": frame_detections(i)} for i in range(40)]
    payload = {"camera": "gate-1", "width": 1280, "height": 720, "fps": 2, "frames": frames}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: {len(frames)} frames")


if __name__ == "__main__":
    main()
