from conftest import det, frame, make_rule

from sitecv.rules.kinds import in_zone, missing_nearby, missing_ppe, present, too_close

PERSON = (400, 200, 500, 600)          # 400 px tall in a 1000 px frame
HELMET_ON_HEAD = (420, 190, 480, 250)
HELMET_ON_GROUND = (600, 900, 650, 950)
VEST_ON_BODY = (410, 300, 490, 450)

HELMET_RULE = dict(kind="missing_ppe", subject="person", params={"checks": [{"item": "helmet", "roi": [0.0, 0.3]}]})
DUAL_RULE = dict(kind="missing_ppe", subject="person", params={
    "checks": [{"item": "helmet", "roi": [0.0, 0.3]}, {"item": "vest", "roi": [0.2, 0.75]}],
    "require_all_missing": True})


def run(fn, rule, dets, **kw):
    return fn(rule, frame(dets, **kw), list(dets))


def test_helmet_on_head_is_fine():
    assert run(missing_ppe, make_rule(**HELMET_RULE), [det("person", PERSON), det("helmet", HELMET_ON_HEAD)]) == []


def test_missing_helmet_is_a_hit():
    hits = run(missing_ppe, make_rule(**HELMET_RULE), [det("person", PERSON)])
    assert len(hits) == 1 and hits[0].note == "missing: helmet"


def test_helmet_on_the_ground_does_not_count():
    assert len(run(missing_ppe, make_rule(**HELMET_RULE), [det("person", PERSON), det("helmet", HELMET_ON_GROUND)])) == 1


def test_low_score_helmet_does_not_count():
    assert len(run(missing_ppe, make_rule(**HELMET_RULE), [det("person", PERSON), det("helmet", HELMET_ON_HEAD, 0.1)])) == 1


def test_low_score_person_is_not_judged():
    assert run(missing_ppe, make_rule(**HELMET_RULE), [det("person", PERSON, 0.1)]) == []


def test_far_away_person_is_not_judged():
    rule = make_rule(min_subject_height=0.5, **HELMET_RULE)
    assert run(missing_ppe, rule, [det("person", PERSON)]) == []


def test_dual_rule_needs_both_missing():
    rule = make_rule(**DUAL_RULE)
    assert run(missing_ppe, rule, [det("person", PERSON), det("vest", VEST_ON_BODY)]) == []
    hits = run(missing_ppe, rule, [det("person", PERSON)])
    assert hits[0].note == "missing: helmet, vest"


def test_look_alike_hat_is_kept_as_evidence():
    rule = make_rule(kind="missing_ppe", subject="person",
                     params={"checks": [{"item": "helmet", "roi": [0.0, 0.3]}], "distractors": ["sun_hat"]})
    hits = run(missing_ppe, rule, [det("person", PERSON), det("sun_hat", HELMET_ON_HEAD)])
    assert [d.label for d in hits[0].evidence] == ["sun_hat"]


def test_each_person_is_judged_separately():
    other = (700, 200, 800, 600)
    hits = run(missing_ppe, make_rule(**HELMET_RULE),
               [det("person", PERSON), det("helmet", HELMET_ON_HEAD), det("person", other)])
    assert [h.subject.box for h in hits] == [other]


def test_in_drawn_zone():
    rule = make_rule(kind="in_zone", subject="person", params={"zone_kind": "restricted"})
    zone = {"restricted": [[(300, 500), (700, 500), (700, 700), (300, 700)]]}
    assert len(run(in_zone, rule, [det("person", PERSON)], zones=zone)) == 1
    assert run(in_zone, rule, [det("person", (0, 0, 50, 100))], zones=zone) == []


def test_in_detected_zone():
    rule = make_rule(kind="in_zone", subject="person", params={"zone_labels": ["warning_zone"]})
    hits = run(in_zone, rule, [det("person", PERSON), det("warning_zone", (350, 550, 650, 650))])
    assert [d.label for d in hits[0].evidence] == ["warning_zone"]


def test_too_close_to_machine():
    rule = make_rule(kind="too_close", subject="person", params={"hazards": ["excavator"], "max_gap": 0.5})
    assert len(run(too_close, rule, [det("person", PERSON), det("excavator", (550, 300, 900, 600))])) == 1
    assert run(too_close, rule, [det("person", PERSON), det("excavator", (750, 300, 950, 600))]) == []


def test_under_suspended_load():
    rule = make_rule(kind="too_close", subject="person",
                     params={"hazards": ["suspended_load"], "relation": "below", "side_margin": 0.2})
    assert len(run(too_close, rule, [det("person", PERSON), det("suspended_load", (380, 0, 520, 120))])) == 1
    assert run(too_close, rule, [det("person", PERSON), det("suspended_load", (800, 0, 900, 120))]) == []


def test_present():
    rule = make_rule(kind="present", params={"labels": ["smoke", "flame"]})
    assert len(run(present, rule, [det("flame", (10, 10, 50, 50))])[0].evidence) == 1
    assert run(present, rule, [det("flame", (10, 10, 50, 50), 0.1)]) == []


def test_missing_extinguisher_near_hot_work():
    rule = make_rule(kind="missing_nearby", params={"anchors": ["flame"], "required": ["fire_extinguisher"], "max_dist": 0.1})
    flame = det("flame", (100, 100, 150, 150))
    assert run(missing_nearby, rule, [flame, det("fire_extinguisher", (200, 100, 230, 160))]) == []
    assert len(run(missing_nearby, rule, [flame, det("fire_extinguisher", (900, 900, 930, 960))])) == 1
    assert run(missing_nearby, rule, [det("fire_extinguisher", (900, 900, 930, 960))]) == []
