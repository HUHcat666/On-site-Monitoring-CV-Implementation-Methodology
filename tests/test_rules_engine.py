import json

import pytest
from conftest import det, frame

from sitecv.rules import Detection, Frame, RuleEngine, Voter, load_pack

PERSON = (400, 200, 500, 600)
HELMET = (420, 190, 480, 250)
VEST = (410, 300, 490, 450)


# ---------------------------------------------------------------- voting

def test_voter_needs_k_of_n():
    v = Voter()
    results = [v.update("cam", hit, 3, 5, t, 0) for t, hit in enumerate([1, 0, 1, 0, 1])]
    assert results == [False, False, False, False, True]
    assert v.votes("cam") == (3, 5)


def test_voter_window_slides():
    v = Voter()
    for t, hit in enumerate([1, 1, 0, 0, 0, 0]):
        v.update("cam", hit, 2, 3, t, 0)
    assert v.votes("cam") == (0, 3)


def test_voter_cooldown():
    v = Voter()
    fired = [t for t in range(10) if v.update("cam", True, 1, 1, float(t), cooldown_s=4)]
    assert fired == [0, 4, 8]


def test_voter_does_not_fire_on_a_miss_frame():
    v = Voter()
    v.update("cam", True, 1, 3, 0, 0)
    assert v.update("cam", False, 1, 3, 1, 0) is False


def test_voter_keys_are_independent_and_resettable():
    v = Voter()
    v.update("a", True, 2, 2, 0, 0)
    assert v.update("b", True, 2, 2, 1, 0) is False
    assert v.update("a", True, 2, 2, 1, 0) is True
    v.reset("a")
    assert v.votes("a") == (0, 0) and v.votes("b") == (1, 1)
    v.reset()
    assert v.votes("b") == (0, 0)


# ---------------------------------------------------------------- engine

@pytest.fixture
def ppe_pack(root):
    return load_pack(root / "configs" / "rules" / "ppe_demo.yaml")


@pytest.fixture
def example_pack(root):
    return load_pack(root / "configs" / "rules" / "examples.yaml")


def test_quickstart_sequence_fires_exactly_two_alerts(root, ppe_pack):
    clip = json.loads((root / "examples" / "detections" / "ppe_sequence.json").read_text(encoding="utf-8"))
    engine = RuleEngine(ppe_pack, ["Person", "helmet", "vest"])
    fired = []
    for f in clip["frames"]:
        fr = Frame(clip["camera"], f["t"], clip["width"], clip["height"],
                   [Detection(d["label"], d["score"], tuple(d["box"])) for d in f["detections"]])
        fired += engine.evaluate(fr)
    assert [(a.rule_id, a.level, a.timestamp) for a in fired] == [
        ("no_helmet", "orange", 9.0), ("no_helmet_and_vest", "red", 17.5)]
    assert all(a.norm_ref for a in fired)


def test_rules_switch_off_when_the_model_lacks_a_class(ppe_pack):
    engine = RuleEngine(ppe_pack, ["Person", "helmet"])
    assert [r.id for r in engine.active] == ["no_helmet"]
    assert engine.disabled == {"no_vest": "model has no class for: vest",
                               "no_helmet_and_vest": "model has no class for: vest"}
    assert engine.describe()["disabled"] == engine.disabled


def test_aliases_map_model_names(ppe_pack):
    engine = RuleEngine(ppe_pack, ["worker", "hardhat", "reflective_vest"])
    assert len(engine.active) == 3
    dets = engine.canonicalise([Detection("worker", 0.9, PERSON), Detection("hardhat", 0.9, HELMET),
                                Detection("cat", 0.9, (0, 0, 1, 1))])
    assert [d.label for d in dets] == ["person", "helmet"]


def test_still_image_skips_voting_and_red_suppresses_orange(ppe_pack):
    engine = RuleEngine(ppe_pack, ["Person", "helmet", "vest"])
    alerts = engine.evaluate(frame([det("Person", PERSON)]), still_image=True)
    assert [a.rule_id for a in alerts] == ["no_helmet_and_vest"]
    alerts = engine.evaluate(frame([det("Person", PERSON), det("vest", VEST)]), still_image=True)
    assert [a.rule_id for a in alerts] == ["no_helmet"]
    assert engine.evaluate(frame([det("Person", PERSON), det("vest", VEST), det("helmet", HELMET)]),
                           still_image=True) == []


def test_hits_are_reported_per_rule(ppe_pack):
    engine = RuleEngine(ppe_pack, ["Person", "helmet", "vest"])
    hits = engine.hits(frame([det("Person", PERSON), det("vest", VEST)]))
    assert {k: len(v) for k, v in hits.items()} == {"no_helmet": 1, "no_vest": 0, "no_helmet_and_vest": 0}


def test_voting_is_per_camera(ppe_pack):
    engine = RuleEngine(ppe_pack, ["Person", "helmet", "vest"])
    bare = [det("Person", PERSON), det("vest", VEST)]
    out = []
    for t in range(6):
        out += engine.evaluate(frame(bare, t=t, camera="a" if t % 2 else "b"))
    assert out == []  # 3 hits on each camera, 6 needed on one camera


def test_alert_to_dict_is_json_ready(ppe_pack):
    engine = RuleEngine(ppe_pack, ["Person", "helmet", "vest"])
    alert = engine.evaluate(frame([det("Person", PERSON), det("vest", VEST)]), still_image=True)[0]
    data = json.loads(json.dumps(alert.to_dict(), ensure_ascii=False))
    assert data["title"] == "未佩戴安全帽" and data["hits"][0]["subject"]["box"] == list(map(float, PERSON))


def test_example_pack_end_to_end(example_pack):
    engine = RuleEngine(example_pack, ["person", "warning_zone", "excavator", "truck", "suspended_load",
                                       "smoke", "flame", "fire_extinguisher"])
    assert engine.disabled == {}
    scene = [det("person", PERSON), det("suspended_load", (380, 0, 520, 120)), det("flame", (100, 100, 150, 150))]
    fired = {a.rule_id for a in engine.evaluate(frame(scene), still_image=True)}
    assert fired == {"person_under_load", "smoke_or_flame", "hot_work_without_extinguisher"}


def test_example_pack_without_zone_classes(example_pack):
    engine = RuleEngine(example_pack, ["person"])
    assert [r.id for r in engine.active] == ["person_in_restricted_zone"]
    zone = {"restricted": [[(300, 500), (700, 500), (700, 700), (300, 700)]]}
    alerts = engine.evaluate(frame([det("person", PERSON)], zones=zone), still_image=True)
    assert [a.rule_id for a in alerts] == ["person_in_restricted_zone"]


def test_smoke_rule_fires_on_first_frame_then_cools_down(example_pack):
    engine = RuleEngine(example_pack, ["smoke", "flame", "fire_extinguisher"])
    times = [t for t in range(0, 70, 5)
             if engine.evaluate(frame([det("smoke", (0, 0, 50, 50))], t=float(t)))]
    assert times == [0, 30, 60]
