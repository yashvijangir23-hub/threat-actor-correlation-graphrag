"""Hybrid retriever: BM25 + dense vectors fused with Reciprocal Rank Fusion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tgrag.graph.knowledge_graph import DocumentStore
from tgrag.models import Document
from tgrag.retrieval.embeddings import Embedder
from tgrag.retrieval.lexical import BM25Index


@dataclass
class ScoredDoc:
    doc: Document
    score: float


class HybridRetriever:
    def __init__(self, store: DocumentStore, embedder: Embedder, rrf_k: int = 60):
        self._docs = store.documents
        self._embedder, self._rrf_k = embedder, rrf_k
        texts = [f"{d.title}. {d.text}" for d in self._docs]
        self._bm25 = BM25Index(texts)
        self._matrix = embedder.embed(texts) if texts else np.zeros((0, 1), dtype=np.float32)

    def search(self, query: str, k: int = 8, pool: int = 50) -> list[ScoredDoc]:
        if not self._docs:
            return []
        lex = [i for i, _ in self._bm25.search(query, pool)]
        sims = self._matrix @ self._embedder.embed([query])[0]
        dense = [int(i) for i in np.argsort(-sims)[:pool] if sims[i] > 0]
        fused: dict[int, float] = {}
        for ranking in (lex, dense):
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self._rrf_k + rank + 1)
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [ScoredDoc(self._docs[i], s) for i, s in top]
