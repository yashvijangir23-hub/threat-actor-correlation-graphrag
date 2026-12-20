"""Assembles the graph from ingest batches + a Resolution. The only place that knows about both."""
from __future__ import annotations

from tgrag.graph.knowledge_graph import DocumentStore, KnowledgeGraph
from tgrag.models import (Assertion, Entity, Evidence, IngestBatch, NodeType, Predicate, SourceType,
                          key_type)
from tgrag.resolution.resolver import Resolution
from tgrag.utils.timeutil import utcnow


class GraphBuilder:
    def __init__(self, resolution: Resolution):
        self._res = resolution

    def build(self, batch: IngestBatch) -> tuple[KnowledgeGraph, DocumentStore]:
        g = KnowledgeGraph()
        for e in self._res.canonical.values():
            g.add_entity(e)

        for a in batch.assertions:
            s, o = self._res.remap(a.subject), self._res.remap(a.object)
            if s == o:
                continue
            for k in (s, o):
                if k not in g:
                    g.add_entity(self._stub(k))
            g.add_evidence(s, a.predicate, o, a.evidence)

        # alias collisions between two ATT&CK groups -> explicit, queryable 'overlaps_with' edges
        for a, b, alias in self._res.overlaps:
            if a in g and b in g:
                g.add_evidence(a, Predicate.OVERLAPS_WITH, b, Evidence(
                    SourceType.CURATED, f"alias-overlap:{a}:{b}:{alias}", utcnow(), snippet=f"share alias '{alias}'"))

        docs = []
        for d in batch.documents:
            d.entity_keys = list(dict.fromkeys(self._res.remap(k) for k in d.entity_keys if self._res.remap(k) in g))
            docs.append(d)
        for e in g.entities():                                   # entity "cards" make every node retrievable
            if e.type is not NodeType.REPORT:
                docs.append(self._card(e))
        return g, DocumentStore(docs)

    @staticmethod
    def _stub(key: str) -> Entity:
        t = key_type(key)
        ident = key.split(":", 1)[1]
        return Entity(key, t, ident.lstrip("~").upper() if t is NodeType.THREAT_ACTOR else ident, authoritative=False)

    @staticmethod
    def _card(e: Entity):
        from tgrag.models import Document
        bits = [f"{e.type.value.replace('_', ' ')}: {e.name}"]
        if e.aliases:
            bits.append("Also known as " + ", ".join(e.aliases[:12]) + ".")
        if e.description:
            bits.append(e.description[:700])
        return Document(f"card:{e.key}", SourceType.MITRE if e.authoritative else SourceType.BLOG, e.name,
                        " ".join(bits), entity_keys=[e.key])
