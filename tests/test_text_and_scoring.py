from datetime import datetime, timedelta, timezone

import pytest

from tgrag.models import Evidence, Predicate, SourceType
from tgrag.scoring.decay import ConfidenceScorer, DecayPolicy
from tgrag.utils.text import normalize_alias

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def ev(src, days_old, sid="x", url="", scale=1.0):
    return Evidence(src, sid, NOW - timedelta(days=days_old), url, "", scale)


@pytest.mark.parametrize("a,b", [("APT 41", "apt41"), ("APT-41", "APT41"), ("Sandworm Team", "Sandworm"),
                                 ("Winnti Group", "winnti"), ("Threat Group-3390", "TG 3390 ".replace("TG", "Threat"))])
def test_normalize_alias_equivalences(a, b):
    assert normalize_alias(a) == normalize_alias(b)


def test_blog_evidence_halves_at_half_life():
    sc = ConfidenceScorer(DecayPolicy())
    hl = sc.policy.half_life_days[Predicate.EXPLOITS]
    fresh = sc.evidence_score(ev(SourceType.BLOG, 0), Predicate.EXPLOITS, NOW)
    aged = sc.evidence_score(ev(SourceType.BLOG, hl), Predicate.EXPLOITS, NOW)
    assert aged == pytest.approx(fresh / 2, rel=1e-6)


def test_mitre_floor_prevents_vanishing():
    sc = ConfidenceScorer()
    s = sc.evidence_score(ev(SourceType.MITRE, 50 * 365), Predicate.USES, NOW)
    assert s == pytest.approx(0.90 * 0.50)


def test_corroboration_by_independent_sources_beats_single_source():
    sc = ConfidenceScorer()
    one = sc.edge_confidence([ev(SourceType.BLOG, 30, "a", "https://a.com/1")], Predicate.EXPLOITS, NOW)
    two = sc.edge_confidence([ev(SourceType.BLOG, 30, "a", "https://a.com/1"),
                              ev(SourceType.BLOG, 30, "b", "https://b.com/2")], Predicate.EXPLOITS, NOW)
    assert two > one


def test_same_domain_is_not_independent():
    sc = ConfidenceScorer()
    one = sc.edge_confidence([ev(SourceType.BLOG, 30, "a", "https://a.com/1")], Predicate.EXPLOITS, NOW)
    same = sc.edge_confidence([ev(SourceType.BLOG, 30, "a", "https://a.com/1"),
                               ev(SourceType.BLOG, 30, "b", "https://a.com/2")], Predicate.EXPLOITS, NOW)
    assert same == pytest.approx(one)


def test_confidence_bounded_and_monotone_in_age():
    sc = ConfidenceScorer()
    vals = [sc.edge_confidence([ev(SourceType.BLOG, d)], Predicate.USES, NOW) for d in (0, 100, 1000, 5000)]
    assert all(0 <= v <= 1 for v in vals) and vals == sorted(vals, reverse=True)


def test_policy_from_config_overrides():
    p = DecayPolicy.from_config({"base_weight": {"blog": 0.2}, "half_life_days": {"uses": 10}})
    assert p.base_weight[SourceType.BLOG] == 0.2 and p.half_life_days[Predicate.USES] == 10
