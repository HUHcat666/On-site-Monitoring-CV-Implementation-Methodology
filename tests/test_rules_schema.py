import copy

import pytest

from sitecv.rules import RulePackError, load_pack, parse_pack

BASE = {
    "pack": "p",
    "aliases": {"person": ["Person", "worker"], "helmet": ["helmet"]},
    "defaults": {"vote": [6, 10], "cooldown_s": 60, "conf": {"_default": 0.35}},
    "rules": {
        "no_helmet": {
            "title": "未佩戴安全帽", "kind": "missing_ppe", "level": "orange", "subject": "person",
            "conf": {"helmet": 0.5},
            "params": {"checks": [{"item": "helmet", "roi": [0.0, 0.3]}]},
        }
    },
}


def test_shipped_packs_load(root):
    ppe = load_pack(root / "configs" / "rules" / "ppe_demo.yaml")
    ex = load_pack(root / "configs" / "rules" / "examples.yaml")
    assert {r.id for r in ppe.rules} == {"no_helmet", "no_vest", "no_helmet_and_vest"}
    assert {r.kind for r in ex.rules} == {"in_zone", "too_close", "present", "missing_nearby"}
    assert all(r.norm_ref for r in ppe.rules)


def test_defaults_are_merged():
    rule = parse_pack(BASE).rules[0]
    assert rule.vote == (6, 10)
    assert rule.cooldown_s == 60
    assert rule.min_score("helmet") == 0.5
    assert rule.min_score("person") == 0.35


def test_requires_labels_derived_from_rule():
    rule = parse_pack(BASE).rules[0]
    assert rule.requires_labels == ("person", "helmet")


def test_requires_labels_explicit_wins():
    data = copy.deepcopy(BASE)
    data["rules"]["no_helmet"]["requires_labels"] = ["person"]
    assert parse_pack(data).rules[0].requires_labels == ("person",)


def test_resolve_aliases_and_pass_through():
    pack = parse_pack(BASE)
    assert pack.resolve(["Person", "helmet", "dog"]) == {"Person": "person", "helmet": "helmet", "dog": "dog"}


def test_rule_lookup():
    pack = parse_pack(BASE)
    assert pack.rule("no_helmet").title == "未佩戴安全帽"
    with pytest.raises(KeyError):
        pack.rule("nope")


def _broken(path, value):
    data = copy.deepcopy(BASE)
    node = data["rules"]["no_helmet"]
    *parents, last = path
    for p in parents:
        node = node[p]
    if value is KeyError:
        del node[last]
    else:
        node[last] = value
    return data


@pytest.mark.parametrize("path,value", [
    (("kind",), "teleport"),
    (("level",), "purple"),
    (("title",), ""),
    (("subject",), KeyError),
    (("params", "checks"), []),
    (("params", "checks"), [{"item": "helmet", "roi": [0.5, 0.2]}]),
    (("params", "checks"), [{"roi": [0.0, 0.3]}]),
    (("vote",), [11, 10]),
    (("vote",), [0, 10]),
    (("suppresses",), ["ghost"]),
])
def test_malformed_rules_are_rejected(path, value):
    with pytest.raises(RulePackError):
        parse_pack(_broken(path, value))


@pytest.mark.parametrize("rule", [
    {"title": "z", "kind": "in_zone", "level": "red", "subject": "person", "params": {}},
    {"title": "c", "kind": "too_close", "level": "red", "subject": "person", "params": {"hazards": []}},
    {"title": "c", "kind": "too_close", "level": "red", "subject": "person", "params": {"hazards": ["crane"], "relation": "inside"}},
    {"title": "p", "kind": "present", "level": "red", "params": {}},
    {"title": "m", "kind": "missing_nearby", "level": "red", "params": {"anchors": ["flame"], "required": ["fire_extinguisher"]}},
])
def test_kind_specific_params_are_checked(rule):
    with pytest.raises(RulePackError):
        parse_pack({"pack": "p", "rules": {"x": rule}})


def test_empty_pack_is_rejected():
    with pytest.raises(RulePackError):
        parse_pack({"pack": "p", "rules": {}})
