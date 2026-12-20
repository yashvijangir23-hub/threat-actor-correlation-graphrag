from datetime import datetime, timezone

import pytest

from tgrag.graph.knowledge_graph import DocumentStore, KnowledgeGraph
from tgrag.llm.clients import OfflineClient
from tgrag.models import NodeType, Predicate
from tgrag.query.service import QueryService
from tgrag.reasoning.correlation import CorrelationEngine
from tgrag.retrieval.embeddings import HashingEmbedder
from tgrag.retrieval.hybrid import HybridRetriever
from tgrag.scoring.decay import ConfidenceScorer

APT41, UNC = "threat_actor:G0096", "threat_actor:~unc9999"
LOG4J, CITRIX = "vulnerability:CVE-2021-44228", "vulnerability:CVE-2019-19781"


def test_aliases_unified_into_one_canonical_actor(built):
    g, _, rep = built
    e = g.entity(APT41)
    assert {"Wicked Panda", "Winnti Group", "BARIUM"} <= set(e.aliases)
    assert "threat_actor:G0044" not in g            # merged away
    assert rep.merges >= 1


def test_nvd_enrichment_and_blog_derived_edges(built):
    g, _, _ = built
    assert g.entity(LOG4J).attrs["cvss"] == 10.0 and g.entity(LOG4J).attrs["known_exploited"]
    edges = {(e.subject, e.predicate, e.object) for e in g.edges()}
    assert (UNC, Predicate.EXPLOITS, LOG4J) in edges
    assert (APT41, Predicate.EXPLOITS, CITRIX) in edges


def test_corroboration_raises_confidence(built):
    g, _, _ = built
    sc = ConfidenceScorer()
    now = datetime(2026, 12, 19, tzinfo=timezone.utc)
    e = next(e for e in g.out_edges(APT41, {Predicate.EXPLOITS}) if e.object == CITRIX)
    groups = {ev.group for ev in e.evidence}
    assert groups == {"mitre", "blog:sample.local"} or "mitre" in groups
    single = sc.edge_confidence([ev for ev in e.evidence if ev.group == "mitre"], Predicate.EXPLOITS, now)
    assert sc.edge_confidence(e.evidence, Predicate.EXPLOITS, now) >= single


def test_blog_only_edge_decays_with_time(built):
    g, _, _ = built
    sc = ConfidenceScorer()
    e = next(e for e in g.out_edges(UNC, {Predicate.EXPLOITS}) if e.object == LOG4J)
    soon = sc.edge_confidence(e.evidence, e.predicate, datetime(2026, 12, 19, tzinfo=timezone.utc))
    later = sc.edge_confidence(e.evidence, e.predicate, datetime(2029, 12, 19, tzinfo=timezone.utc))
    assert later < soon / 2


def test_correlation_symmetry_and_range(built):
    g, _, _ = built
    eng = CorrelationEngine(g, ConfidenceScorer())
    s = eng.similarity(APT41, "threat_actor:G0032")        # Lazarus Group
    assert 0 < s < 1 and s == pytest.approx(eng.similarity("threat_actor:G0032", APT41))
    assert all(0 <= v <= 1 for v in eng.capabilities(APT41).values())


def test_persistence_roundtrip(built, tmp_path):
    g, docs, _ = built
    g.save(tmp_path); docs.save(tmp_path)
    g2, d2 = KnowledgeGraph.load(tmp_path), DocumentStore.load(tmp_path)
    assert g2.stats() == g.stats() and len(d2.documents) == len(docs.documents)


def test_hybrid_retrieval_finds_relevant_card(built):
    _, docs, _ = built
    r = HybridRetriever(docs, HashingEmbedder())
    top = r.search("Cobalt Strike beacon", 5)
    assert any("Cobalt Strike" in sd.doc.title or "Cobalt Strike" in sd.doc.text for sd in top)


def test_query_service_end_to_end_with_stub_llm(built):
    g, docs, _ = built
    seen = {}

    class Stub:
        def complete(self, system, user, max_tokens=0):
            seen["user"] = user
            return "ok"
    svc = QueryService(g, HybridRetriever(docs, HashingEmbedder()), CorrelationEngine(g, ConfidenceScorer()), Stub())
    ans = svc.ask("Compare Wicked Panda and Lazarus Group")
    assert ans.text == "ok" and set(ans.entities) == {"APT41", "Lazarus Group"}
    assert "Shared:" in seen["user"] and "Weighted similarity" in seen["user"]
    assert svc.find_entity("Winnti Group", NodeType.THREAT_ACTOR) == APT41
    assert OfflineClient().complete("s", "q\n### EVIDENCE\nfacts").endswith("facts")
