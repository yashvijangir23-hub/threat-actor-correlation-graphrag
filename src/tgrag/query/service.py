"""Query orchestration: link entities -> hybrid retrieval -> graph expansion/correlation -> LLM answer."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from tgrag.extract.gazetteer import Gazetteer
from tgrag.graph.knowledge_graph import KnowledgeGraph
from tgrag.llm.clients import LLMClient
from tgrag.llm.prompts import SYSTEM, build_user_prompt
from tgrag.models import NodeType
from tgrag.reasoning.correlation import CorrelationEngine, Fact
from tgrag.reasoning.expansion import expand
from tgrag.retrieval.hybrid import HybridRetriever
from tgrag.utils.text import clip

COMPARE_WORDS = re.compile(r"\b(compare|versus|vs\.?|differ|overlap|shared|common|same as|related|linked)\b", re.I)
SIMILAR_WORDS = re.compile(r"\b(similar|related|resembl|correlat|like)\b", re.I)


@dataclass
class Answer:
    text: str
    entities: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)


class QueryService:
    def __init__(self, graph: KnowledgeGraph, retriever: HybridRetriever, engine: CorrelationEngine,
                 llm: LLMClient, ambiguous: Optional[set[str]] = None, hops: int = 2, min_conf: float = 0.1,
                 top_k: int = 8, max_tokens: int = 1200):
        self.g, self.retriever, self.engine, self.llm = graph, retriever, engine, llm
        self.gaz = Gazetteer(graph.entities(), ambiguous)
        self.hops, self.min_conf, self.top_k, self.max_tokens = hops, min_conf, top_k, max_tokens

    # -- entity lookup helpers (also used by CLI) -----------------------------------------------
    def find_entity(self, name: str, node_type: Optional[NodeType] = None) -> Optional[str]:
        keys = self.gaz.resolve_name(name)
        if node_type:
            keys = [k for k in keys if k.startswith(node_type.value + ":")]
        if keys:
            return keys[0]
        for e in self.g.entities(node_type):                        # fall back to exact id / name
            if name.casefold() in (e.name.casefold(), e.key.split(":", 1)[1].casefold()) or \
               name in sum(e.external_ids.values(), []):
                return e.key
        return None

    def ask(self, question: str, as_of: Optional[datetime] = None) -> Answer:
        linked = list(dict.fromkeys(m.key for m in self.gaz.find(question)))
        actors = [k for k in linked if k.startswith(("threat_actor:", "campaign:"))]
        docs = self.retriever.search(question, self.top_k)
        seeds: dict[str, float] = {k: 1.0 for k in linked}
        for rank, sd in enumerate(docs):
            for k in sd.doc.entity_keys[:4]:
                if k in self.g and not k.startswith("report:"):
                    seeds.setdefault(k, 0.5 / (1 + rank))
        facts: list[Fact] = []
        extras: list[str] = []
        for a in actors[:3]:
            facts += self.engine.profile_facts(a, as_of, self.min_conf)
        facts += expand(self.g, self.engine, seeds, self.hops, self.min_conf, 25, as_of)
        if len(actors) >= 2 and COMPARE_WORDS.search(question):
            extras += self._compare(actors[0], actors[1], as_of)
        elif len(actors) == 1 and SIMILAR_WORDS.search(question):
            extras += self._related(actors[0], as_of)
        seen, lines = set(), []
        for f in facts:
            if f.line() not in seen:
                seen.add(f.line())
                lines.append(f.line())
        lines = lines[:45]
        passages = [f"{sd.doc.title} ({sd.doc.source_type.value}{', ' + sd.doc.published.date().isoformat() if sd.doc.published else ''}): "
                    f"{clip(sd.doc.text, 450)}" for sd in docs[:5]]
        prompt = build_user_prompt(question, lines, passages, extras)
        text = self.llm.complete(SYSTEM, prompt, self.max_tokens)
        return Answer(text, [self.g.entity(k).name for k in linked], lines + extras,
                      [{"title": sd.doc.title, "url": sd.doc.url, "source": sd.doc.source_type.value} for sd in docs[:5]])

    def _compare(self, a: str, b: str, as_of) -> list[str]:
        na, nb = self.g.entity(a).name, self.g.entity(b).name
        out = [f"Weighted similarity {na} vs {nb}: {self.engine.similarity(a, b, as_of):.2f}"]
        for k, c in self.engine.shared(a, b, as_of, 10):
            out.append(f"Shared: {self.g.entity(k).name} ({k.split(':')[0]}), joint confidence {c:.2f}")
        return out

    def _related(self, a: str, as_of) -> list[str]:
        return [f"Related to {self.g.entity(a).name}: {self.g.entity(k).name} (similarity {s:.2f})"
                for k, s in self.engine.related(a, None, as_of, 6)]
