"""Graph reasoning over confidence-weighted edges: profiles, similarity, shared infrastructure."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from tgrag.graph.knowledge_graph import Edge, KnowledgeGraph
from tgrag.models import NodeType, Predicate
from tgrag.scoring.decay import ConfidenceScorer

CAPABILITY_TYPES = ("technique", "software", "vulnerability")


@dataclass
class Fact:
    subject: str
    predicate: str
    object: str
    confidence: float
    sources: list[str]
    note: str = ""

    def line(self) -> str:
        src = ", ".join(self.sources[:3])
        return f"{self.subject} --{self.predicate}--> {self.object} [conf {self.confidence:.2f}; {src}]{(' ' + self.note) if self.note else ''}"


def _noisy_or(a: float, b: float) -> float:
    return 1 - (1 - a) * (1 - b)


class CorrelationEngine:
    def __init__(self, graph: KnowledgeGraph, scorer: ConfidenceScorer):
        self.g, self.scorer = graph, scorer

    def conf(self, edge: Edge, as_of: Optional[datetime]) -> float:
        return self.scorer.edge_confidence(edge.evidence, edge.predicate, as_of)

    # -- capability vector: what an actor/campaign is believed to use or exploit -----------------
    def capabilities(self, key: str, as_of: Optional[datetime] = None, min_conf: float = 0.0) -> dict[str, float]:
        """key -> confidence. Includes capabilities inherited from attributed campaigns (conf * attribution conf)."""
        vec: dict[str, float] = {}

        def add(k: str, c: float) -> None:
            if c >= min_conf:
                vec[k] = _noisy_or(vec.get(k, 0.0), c)

        for e in self.g.out_edges(key, {Predicate.USES, Predicate.EXPLOITS}):
            add(e.object, self.conf(e, as_of))
        if self.g.entity(key).type is NodeType.THREAT_ACTOR:
            for attr in self.g.in_edges(key, {Predicate.ATTRIBUTED_TO}):
                a_conf = self.conf(attr, as_of)
                for e in self.g.out_edges(attr.subject, {Predicate.USES, Predicate.EXPLOITS}):
                    add(e.object, a_conf * self.conf(e, as_of))
        # techniques implied by software the actor uses (down-weighted: tool != behaviour)
        for k in [k for k in vec if k.startswith("software:")]:
            for e in self.g.out_edges(k, {Predicate.USES}):
                add(e.object, 0.5 * vec[k] * self.conf(e, as_of))
        return vec

    @staticmethod
    def weighted_jaccard(a: dict[str, float], b: dict[str, float]) -> float:
        keys = a.keys() | b.keys()
        num = sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
        den = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
        return num / den if den else 0.0

    def similarity(self, a: str, b: str, as_of=None) -> float:
        return self.weighted_jaccard(self.capabilities(a, as_of), self.capabilities(b, as_of))

    def shared(self, a: str, b: str, as_of=None, limit: int = 15) -> list[tuple[str, float]]:
        va, vb = self.capabilities(a, as_of), self.capabilities(b, as_of)
        both = [(k, min(va[k], vb[k])) for k in va.keys() & vb.keys()]
        return sorted(both, key=lambda x: -x[1])[:limit]

    def related(self, key: str, node_type: Optional[NodeType] = None, as_of=None, top: int = 8) -> list[tuple[str, float]]:
        """Most similar actors (or campaigns) by confidence-weighted capability overlap."""
        node_type = node_type or self.g.entity(key).type
        mine = self.capabilities(key, as_of)
        scored = []
        for other in self.g.entities(node_type):
            if other.key == key:
                continue
            s = self.weighted_jaccard(mine, self.capabilities(other.key, as_of))
            if s > 0:
                scored.append((other.key, s))
        return sorted(scored, key=lambda x: -x[1])[:top]

    # -- facts for LLM context -----------------------------------------------------------------
    def profile_facts(self, key: str, as_of=None, min_conf: float = 0.1, per_type: int = 8) -> list[Fact]:
        ent = self.g.entity(key)
        facts: list[Fact] = []
        buckets: dict[str, list[Fact]] = {t: [] for t in (*CAPABILITY_TYPES, "campaign")}
        edges = list(self.g.out_edges(key, {Predicate.USES, Predicate.EXPLOITS})) + \
            list(self.g.in_edges(key, {Predicate.ATTRIBUTED_TO}))
        for e in edges:
            other = e.object if e.subject == key else e.subject
            c = self.conf(e, as_of)
            t = other.split(":", 1)[0]
            if c >= min_conf and t in buckets:
                srcs = sorted({ev.group for ev in e.evidence})
                buckets[t].append(Fact(ent.name, e.predicate.value, self.g.entity(other).name, c, srcs))
        for fs in buckets.values():
            facts += sorted(fs, key=lambda f: -f.confidence)[:per_type]
        for ov in self.g.out_edges(key, {Predicate.OVERLAPS_WITH}):
            facts.append(Fact(ent.name, "overlaps_with", self.g.entity(ov.object).name, 1.0, ["curated"], "(shared alias)"))
        return facts
