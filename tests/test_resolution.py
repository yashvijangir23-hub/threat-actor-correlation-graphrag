from tgrag.models import Entity, NodeType
from tgrag.resolution.resolver import EntityResolver, MergeHint

A = NodeType.THREAT_ACTOR


def actor(key, name, aliases=(), auth=True):
    return Entity(key, A, name, list(aliases), authoritative=auth, external_ids={"mitre_attack": [key.split(":")[1]]} if auth else {})


def test_hint_merges_authoritative_and_honours_canonical():
    ents = [actor("threat_actor:G0044", "Winnti Group", ["Blackfly"]),
            actor("threat_actor:G0096", "APT41", ["Wicked Panda", "BARIUM"])]
    res = EntityResolver([MergeHint(A, ("APT41", "Winnti Group"), "APT41")]).resolve(ents)
    assert len(res.canonical) == 1
    canon = res.canonical["threat_actor:G0096"]
    assert canon.name == "APT41" and {"Winnti Group", "Blackfly", "Wicked Panda"} <= set(canon.aliases)
    assert canon.external_ids["mitre_attack"] == ["G0096", "G0044"] or set(canon.external_ids["mitre_attack"]) == {"G0044", "G0096"}
    assert res.remap("threat_actor:G0044") == "threat_actor:G0096"


def test_two_authoritative_actors_sharing_alias_are_not_merged_but_reported():
    ents = [actor("threat_actor:G1", "Alpha", ["Shared"]), actor("threat_actor:G2", "Beta", ["Shared"])]
    res = EntityResolver().resolve(ents)
    assert len(res.canonical) == 2 and len(res.overlaps) == 1


def test_weak_entity_merges_into_authoritative_by_alias():
    ents = [actor("threat_actor:G0096", "APT41", ["Wicked Panda"]), actor("threat_actor:~wickedpanda", "WICKED PANDA", ["Wicked Panda"], auth=False)]
    res = EntityResolver().resolve(ents)
    assert res.remap("threat_actor:~wickedpanda") == "threat_actor:G0096" and len(res.canonical) == 1


def test_weak_entity_cannot_bridge_two_authoritative_groups():
    ents = [actor("threat_actor:G1", "Alpha", ["a1"]), actor("threat_actor:G2", "Beta", ["b1"]),
            actor("threat_actor:~x", "X", ["a1", "b1"], auth=False)]
    res = EntityResolver().resolve(ents)
    assert res.remap("threat_actor:G1") != res.remap("threat_actor:G2")


def test_fuzzy_match_for_weak_only():
    ents = [actor("threat_actor:G7", "Kimsukyy-Actor", []), actor("threat_actor:~kimsukyyactr", "Kimsukyy-Actr", [], auth=False)]
    res = EntityResolver(fuzzy_threshold=0.9).resolve(ents)
    assert res.remap("threat_actor:~kimsukyyactr") == "threat_actor:G7"
    assert any(m.reason == "fuzzy" for m in res.merges)


def test_resolution_is_idempotent():
    ents = [actor("threat_actor:G0044", "Winnti Group"), actor("threat_actor:G0096", "APT41")]
    r = EntityResolver([MergeHint(A, ("APT41", "Winnti Group"), "APT41")])
    first = r.resolve(ents)
    second = r.resolve(first.canonical.values())
    assert set(first.canonical) == set(second.canonical)
