"""Loads a built store and assembles a ready QueryService (composition root for the query side)."""
from __future__ import annotations

from tgrag.config import Settings
from tgrag.graph.knowledge_graph import DocumentStore, KnowledgeGraph
from tgrag.llm.clients import make_llm
from tgrag.pipeline import load_ambiguous
from tgrag.query.service import QueryService
from tgrag.reasoning.correlation import CorrelationEngine
from tgrag.retrieval.embeddings import make_embedder
from tgrag.retrieval.hybrid import HybridRetriever
from tgrag.scoring.decay import ConfidenceScorer, DecayPolicy


def load_service(settings: Settings, llm=None) -> QueryService:
    store = settings.path("paths.store_dir")
    if not (store / "graph.json").exists():
        raise SystemExit(f"No built graph at {store}. Run `tgrag build` first (or `tgrag build --sample`).")
    graph = KnowledgeGraph.load(store)
    docs = DocumentStore.load(store)
    scorer = ConfidenceScorer(DecayPolicy.from_config(settings.get("scoring", {})))
    retriever = HybridRetriever(docs, make_embedder(settings.get("retrieval.embedder", "hashing")))
    llm = llm or make_llm(settings.get("llm.provider", "auto"), settings.anthropic_api_key, settings.llm_model)
    return QueryService(graph, retriever, CorrelationEngine(graph, scorer), llm,
                        load_ambiguous(settings.root / "data" / "ambiguous_aliases.txt"),
                        int(settings.get("retrieval.graph_hops", 2)), float(settings.get("retrieval.min_confidence", 0.1)),
                        int(settings.get("retrieval.top_k_docs", 8)), int(settings.get("llm.max_tokens", 1200)))
