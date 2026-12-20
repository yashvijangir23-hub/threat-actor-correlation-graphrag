"""In-memory property graph (networkx MultiDiGraph) with JSON persistence.

Edges are keyed by predicate and carry a *list of Evidence*; confidence is never stored.
Swapping in Neo4j later only requires re-implementing this class's small public surface.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import networkx as nx

from tgrag.models import Document, Entity, Evidence, NodeType, Predicate


@dataclass(frozen=True)
class Edge:
    subject: str
    predicate: Predicate
    object: str
    evidence: tuple[Evidence, ...]


class KnowledgeGraph:
    def __init__(self) -> None:
        self._g = nx.MultiDiGraph()

    # -- mutation ---------------------------------------------------------------------------
    def add_entity(self, entity: Entity) -> None:
        self._g.add_node(entity.key, entity=entity)

    def add_evidence(self, subject: str, predicate: Predicate, obj: str, ev: Evidence) -> None:
        if subject not in self._g or obj not in self._g:
            raise KeyError(f"unknown endpoint for edge {subject} -{predicate.value}-> {obj}")
        if not self._g.has_edge(subject, obj, key=predicate.value):
            self._g.add_edge(subject, obj, key=predicate.value, evidence=[])
        evs: list[Evidence] = self._g[subject][obj][predicate.value]["evidence"]
        if all(e.dedupe_key() != ev.dedupe_key() for e in evs):
            evs.append(ev)

    # -- queries ----------------------------------------------------------------------------
    def __contains__(self, key: str) -> bool:
        return key in self._g

    def entity(self, key: str) -> Entity:
        return self._g.nodes[key]["entity"]

    def entities(self, node_type: Optional[NodeType] = None) -> Iterator[Entity]:
        for _, data in self._g.nodes(data=True):
            e = data["entity"]
            if node_type is None or e.type is node_type:
                yield e

    def out_edges(self, key: str, predicates: Optional[set[Predicate]] = None) -> Iterator[Edge]:
        for s, o, p, data in self._g.out_edges(key, keys=True, data=True):
            pred = Predicate(p)
            if predicates is None or pred in predicates:
                yield Edge(s, pred, o, tuple(data["evidence"]))

    def in_edges(self, key: str, predicates: Optional[set[Predicate]] = None) -> Iterator[Edge]:
        for s, o, p, data in self._g.in_edges(key, keys=True, data=True):
            pred = Predicate(p)
            if predicates is None or pred in predicates:
                yield Edge(s, pred, o, tuple(data["evidence"]))

    def edges(self) -> Iterator[Edge]:
        for s, o, p, data in self._g.edges(keys=True, data=True):
            yield Edge(s, Predicate(p), o, tuple(data["evidence"]))

    def stats(self) -> dict:
        by_type: dict[str, int] = {}
        for e in self.entities():
            by_type[e.type.value] = by_type.get(e.type.value, 0) + 1
        by_pred: dict[str, int] = {}
        for ed in self.edges():
            by_pred[ed.predicate.value] = by_pred.get(ed.predicate.value, 0) + 1
        return {"nodes": self._g.number_of_nodes(), "edges": self._g.number_of_edges(),
                "nodes_by_type": by_type, "edges_by_predicate": by_pred}

    # -- persistence ------------------------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"entities": [e.to_dict() for e in self.entities()],
                   "edges": [{"s": ed.subject, "p": ed.predicate.value, "o": ed.object,
                              "evidence": [ev.to_dict() for ev in ed.evidence]} for ed in self.edges()]}
        (directory / "graph.json").write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "KnowledgeGraph":
        data = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
        g = cls()
        for e in data["entities"]:
            g.add_entity(Entity.from_dict(e))
        for ed in data["edges"]:
            for ev in ed["evidence"]:
                g.add_evidence(ed["s"], Predicate(ed["p"]), ed["o"], Evidence.from_dict(ev))
        return g


class DocumentStore:
    """Retrieval corpus persisted as JSONL (kept separate from the graph: different lifecycle/consumers)."""

    def __init__(self, documents: Optional[list[Document]] = None):
        self.documents: list[Document] = documents or []

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "documents.jsonl", "w", encoding="utf-8") as fh:
            for d in self.documents:
                fh.write(json.dumps(d.to_dict()) + "\n")

    @classmethod
    def load(cls, directory: Path) -> "DocumentStore":
        path = directory / "documents.jsonl"
        docs = [Document.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return cls(docs)
