"""HTTP API + static UI. A thin adapter over QueryService/CorrelationEngine: no business logic lives here."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from tgrag.models import Predicate
from tgrag.query.service import QueryService
from tgrag.reasoning.expansion import STRUCTURAL
from tgrag.utils.text import normalize_alias
from tgrag.utils.timeutil import parse_ts

STATIC = Path(__file__).parent / "static"


class AskBody(BaseModel):
    question: str
    as_of: Optional[str] = None


def create_app(svc: QueryService) -> FastAPI:
    app = FastAPI(title="Threat Actor GraphRAG")
    g, eng = svc.g, svc.engine
    names = [(normalize_alias(n), e.key) for e in g.entities() if e.type.value != "report" for n in e.all_names()]

    def when(v):
        return parse_ts(v) if v else None

    def need(key: str) -> str:
        if key not in g:
            raise HTTPException(404, f"unknown entity {key}")
        return key

    def brief(k: str) -> dict:
        e = g.entity(k)
        return {"key": k, "name": e.name, "type": e.type.value}

    def neighbors(key, as_of, min_conf):
        rows = []
        for e in [*g.out_edges(key, STRUCTURAL), *g.in_edges(key, STRUCTURAL)]:
            c = eng.conf(e, as_of)
            if c >= min_conf:
                rows.append({"s": e.subject, "o": e.object, "p": e.predicate.value, "conf": round(c, 3),
                             "sources": sorted({v.group for v in e.evidence}),
                             "other": e.object if e.subject == key else e.subject})
        return sorted(rows, key=lambda r: -r["conf"])

    @app.get("/api/stats")
    def stats():
        return g.stats()

    @app.get("/api/featured")
    def featured():
        actors = sorted(g.entities(), key=lambda e: -sum(1 for _ in g.out_edges(e.key)) if e.type.value == "threat_actor" else 1)
        return [brief(e.key) for e in actors[:8] if e.type.value == "threat_actor"]

    @app.get("/api/search")
    def search(q: str, limit: int = 12):
        nq = normalize_alias(q)
        if len(nq) < 2:
            return []
        scored: dict[str, int] = {}
        for n, k in names:
            s = 3 if n == nq else 2 if n.startswith(nq) else 1 if nq in n else 0
            if s:
                scored[k] = max(scored.get(k, 0), s)
        top = sorted(scored, key=lambda k: (-scored[k], g.entity(k).type.value != "threat_actor", g.entity(k).name))[:limit]
        return [{**brief(k), "aliases": g.entity(k).aliases[:3]} for k in top]

    @app.get("/api/entity")
    def entity(key: str, as_of: Optional[str] = None, min_conf: float = 0.1):
        need(key)
        e, t = g.entity(key), when(as_of)
        related = []
        if e.type.value in ("threat_actor", "campaign"):
            related = [{**brief(k), "similarity": round(s, 3)} for k, s in eng.related(key, None, t, 6)]
        conns = [{**brief(r["other"]), "predicate": r["p"], "outgoing": r["s"] == key, "conf": r["conf"], "sources": r["sources"]}
                 for r in neighbors(key, t, min_conf)[:60]]
        return {**brief(key), "aliases": e.aliases, "ids": e.external_ids, "description": e.description[:1200],
                "attrs": e.attrs, "merged_from": e.merged_from, "connections": conns, "related": related}

    @app.get("/api/graph")
    def graph(key: str, hops: int = 1, limit: int = 45, as_of: Optional[str] = None, min_conf: float = 0.1):
        need(key)
        t, nodes, edges = when(as_of), {key: brief(key)}, {}
        frontier = [key]
        for hop in range(max(1, min(hops, 2))):
            nxt = []
            for k in frontier:
                for r in neighbors(k, t, min_conf)[: limit if hop == 0 else 6]:
                    nodes.setdefault(r["other"], brief(r["other"]))
                    edges[(r["s"], r["p"], r["o"])] = {"s": r["s"], "o": r["o"], "p": r["p"], "conf": r["conf"]}
                    if g.entity(r["other"]).type.value in ("campaign", "software", "threat_actor"):
                        nxt.append(r["other"])
            frontier = nxt[:12]
        nodes[key]["center"] = True
        return {"nodes": list(nodes.values()), "edges": list(edges.values())}

    @app.get("/api/edge")
    def edge(s: str, p: str, o: str, as_of: Optional[str] = None):
        t = when(as_of)
        for e in g.out_edges(need(s), {Predicate(p)}):
            if e.object == o:
                return {"subject": brief(s), "object": brief(o), "predicate": p, "confidence": round(eng.conf(e, t), 3),
                        "evidence": eng.scorer.explain(e.evidence, e.predicate, t)}
        raise HTTPException(404, "edge not found")

    @app.get("/api/compare")
    def compare(a: str, b: str, as_of: Optional[str] = None):
        ka, kb = svc.find_entity(a), svc.find_entity(b)
        if not ka or not kb:
            raise HTTPException(404, f"could not resolve '{a if not ka else b}'")
        t = when(as_of)
        shared = [{**brief(k), "conf": round(c, 3)} for k, c in eng.shared(ka, kb, t, 25)]
        va, vb = eng.capabilities(ka, t), eng.capabilities(kb, t)
        return {"a": brief(ka), "b": brief(kb), "similarity": round(eng.similarity(ka, kb, t), 3), "shared": shared,
                "only_a": len(va.keys() - vb.keys()), "only_b": len(vb.keys() - va.keys())}

    @app.post("/api/ask")
    def ask(body: AskBody):
        ans = svc.ask(body.question, when(body.as_of))
        return {"answer": ans.text, "entities": ans.entities, "facts": ans.facts, "sources": ans.passages}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app
