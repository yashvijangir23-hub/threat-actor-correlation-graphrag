import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from tgrag.llm.clients import OfflineClient
from tgrag.query.service import QueryService
from tgrag.reasoning.correlation import CorrelationEngine
from tgrag.retrieval.embeddings import HashingEmbedder
from tgrag.retrieval.hybrid import HybridRetriever
from tgrag.scoring.decay import ConfidenceScorer
from tgrag.web.api import create_app


@pytest.fixture(scope="module")
def client(built):
    g, docs, _ = built
    svc = QueryService(g, HybridRetriever(docs, HashingEmbedder()), CorrelationEngine(g, ConfidenceScorer()), OfflineClient())
    return TestClient(create_app(svc))


def test_index_and_stats(client):
    assert "Threat Actor GraphRAG" in client.get("/").text
    assert client.get("/api/stats").json()["nodes"] > 100


def test_search_resolves_alias_to_canonical(client):
    r = client.get("/api/search", params={"q": "winnti"}).json()
    assert r and r[0]["name"] == "APT41"


def test_graph_entity_edge_flow(client):
    key = client.get("/api/search", params={"q": "UNC9999"}).json()[0]["key"]
    g = client.get("/api/graph", params={"key": key, "min_conf": 0.1}).json()
    assert any(n.get("center") for n in g["nodes"]) and g["edges"]
    e = next(x for x in g["edges"] if x["p"] == "exploits")
    ev = client.get("/api/edge", params={"s": e["s"], "p": e["p"], "o": e["o"]}).json()
    assert ev["evidence"] and 0 < ev["confidence"] <= 1
    ent = client.get("/api/entity", params={"key": key}).json()
    assert ent["connections"]


def test_as_of_changes_confidence_and_404s(client):
    key = client.get("/api/search", params={"q": "UNC9999"}).json()[0]["key"]
    now = {e["o"]: e["conf"] for e in client.get("/api/graph", params={"key": key, "as_of": "2026-12-19", "min_conf": 0}).json()["edges"]}
    later = {e["o"]: e["conf"] for e in client.get("/api/graph", params={"key": key, "as_of": "2030-01-01", "min_conf": 0}).json()["edges"]}
    assert all(later[k] < now[k] for k in now)
    assert client.get("/api/entity", params={"key": "threat_actor:nope"}).status_code == 404


def test_compare_and_ask(client):
    c = client.get("/api/compare", params={"a": "Wicked Panda", "b": "Lazarus Group"}).json()
    assert c["a"]["name"] == "APT41" and 0 < c["similarity"] < 1 and c["shared"]
    a = client.post("/api/ask", json={"question": "What does APT41 use?"}).json()
    assert a["answer"] and "APT41" in a["entities"]
    assert client.get("/api/compare", params={"a": "zzzz", "b": "APT41"}).status_code == 404
