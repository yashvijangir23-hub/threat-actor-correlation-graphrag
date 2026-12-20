"""Seed-and-expand: spread relevance from seed nodes along confidence-weighted edges."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from tgrag.graph.knowledge_graph import KnowledgeGraph
from tgrag.models import Predicate
from tgrag.reasoning.correlation import CorrelationEngine, Fact

STRUCTURAL = {Predicate.USES, Predicate.EXPLOITS, Predicate.ATTRIBUTED_TO, Predicate.OVERLAPS_WITH}


def expand(graph: KnowledgeGraph, engine: CorrelationEngine, seeds: dict[str, float], hops: int = 2,
           min_conf: float = 0.1, max_facts: int = 40, as_of: Optional[datetime] = None) -> list[Fact]:
    """Return the highest-scoring facts reachable within `hops` of the seeds (score = seed * prod(conf) * 0.7^hop)."""
    best_node: dict[str, float] = dict(seeds)
    frontier = dict(seeds)
    facts: dict[tuple[str, str, str], tuple[float, Fact]] = {}
    for hop in range(hops):
        nxt: dict[str, float] = {}
        for node, score in frontier.items():
            if node not in graph:
                continue
            for e in [*graph.out_edges(node, STRUCTURAL), *graph.in_edges(node, STRUCTURAL)]:
                other = e.object if e.subject == node else e.subject
                c = engine.conf(e, as_of)
                if c < min_conf:
                    continue
                s = score * c * (0.7 ** hop)
                fid = (e.subject, e.predicate.value, e.object)
                fact = Fact(graph.entity(e.subject).name, e.predicate.value, graph.entity(e.object).name, c,
                            sorted({ev.group for ev in e.evidence}))
                if fid not in facts or facts[fid][0] < s:
                    facts[fid] = (s, fact)
                if s > best_node.get(other, 0.0):
                    best_node[other] = s
                    nxt[other] = s
        frontier = dict(sorted(nxt.items(), key=lambda x: -x[1])[:60])      # beam: keep graph walks bounded
    ranked = sorted(facts.values(), key=lambda x: -x[0])
    return [f for _, f in ranked[:max_facts]]
