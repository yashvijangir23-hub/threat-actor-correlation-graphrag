from datetime import datetime, timezone

from tgrag.extract.analyzer import ReportAnalyzer
from tgrag.extract.gazetteer import Gazetteer
from tgrag.ingest.blogs import Article, extract_paragraphs, parse_feed
from tgrag.models import Entity, NodeType, Predicate


def ent(key, t, name, aliases=()):
    return Entity(key, t, name, list(aliases))


ENTS = [ent("threat_actor:G1", NodeType.THREAT_ACTOR, "APT41", ["Wicked Panda"]),
        ent("software:S1", NodeType.SOFTWARE, "Cobalt Strike"), ent("software:S2", NodeType.SOFTWARE, "Net"),
        ent("software:S3", NodeType.SOFTWARE, "Rover"),
        ent("threat_actor:G2", NodeType.THREAT_ACTOR, "Dup One", ["Shared Name"]),
        ent("threat_actor:G3", NodeType.THREAT_ACTOR, "Dup Two", ["Shared Name"])]


def test_gazetteer_links_aliases_flexibly():
    g = Gazetteer(ENTS, {"Rover"})
    keys = {m.key for m in g.find("wicked-panda and APT 41 used cobalt strike")}
    assert keys == {"threat_actor:G1", "software:S1"}


def test_gazetteer_ignores_short_and_ambiguous_and_enforces_case():
    g = Gazetteer(ENTS, {"Rover"})
    assert g.find("the net command") == []
    assert g.find("a shared name appeared") == []            # maps to two entities
    assert g.find("my rover ran") == [] and [m.key for m in g.find("The Rover loader")] == ["software:S3"]


def art(paras, when=datetime(2026, 12, 1, tzinfo=timezone.utc)):
    return Article("https://x.com/a", "T", when, paras, "x.com")


def test_analyzer_paragraph_cooccurrence_and_weak_cluster():
    an = ReportAnalyzer(Gazetteer(ENTS), article_level_weight=0.6)
    b = an.analyze(art(["Wicked Panda exploited CVE-2021-44228 and deployed Cobalt Strike across victims.",
                        "A separate cluster named UNC1234 also used T1059.001 on endpoints in the region."]))
    trip = {(a.subject, a.predicate, a.object): a for a in b.assertions}
    assert trip[("threat_actor:G1", Predicate.EXPLOITS, "vulnerability:CVE-2021-44228")].evidence.weight_scale == 1.0
    assert ("threat_actor:G1", Predicate.USES, "software:S1") in trip
    assert ("threat_actor:~unc1234", Predicate.USES, "technique:T1059.001") in trip
    assert any(e.key == "threat_actor:~unc1234" and not e.authoritative for e in b.entities)


def test_article_level_link_is_down_weighted():
    an = ReportAnalyzer(Gazetteer(ENTS), article_level_weight=0.6)
    b = an.analyze(art(["APT41 was active during the reporting period across several sectors worldwide.",
                        "Operators leveraged CVE-2020-0001 against exposed servers during intrusions."]))
    a = next(x for x in b.assertions if x.predicate is Predicate.EXPLOITS)
    assert a.evidence.weight_scale == 0.6


def test_undated_article_is_skipped():
    an = ReportAnalyzer(Gazetteer(ENTS))
    assert an.analyze(art(["APT41 did something"], when=None)).assertions == []


def test_parse_rss_and_atom_and_html():
    rss = "<rss><channel><item><title>A</title><link>https://a/1</link><pubDate>Mon, 03 Mar 2025 10:00:00 GMT</pubDate></item></channel></rss>"
    atom = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>B</title><link rel="alternate" href="https://b/2"/>'
            "<published>2026-01-02T03:04:05Z</published></entry></feed>")
    assert parse_feed(rss)[0][1] == "https://a/1" and parse_feed(atom)[0][1] == "https://b/2"
    html = "<html><nav>skip me please skip me please skip me please skip</nav><article><p>" + "word " * 20 + "</p></article></html>"
    assert len(extract_paragraphs(html)) == 1


def test_gazetteer_spaced_digits_and_lowercase_utility_filter():
    g = Gazetteer(ENTS)
    assert [m.key for m in g.find("tracked as APT 41 and apt-41")] == ["threat_actor:G1", "threat_actor:G1"]
    assert g.find("add a static route to the table") == []
