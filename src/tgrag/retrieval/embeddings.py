"""Pluggable text embedders. Default is a dependency-free signed hashing embedder (uni+bigrams)."""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol, Sequence

import numpy as np

from tgrag.utils.text import tokens


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokens(t)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f, c in Counter(feats).items():
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
                out[i, h % self.dim] += (1 if (h >> 63) & 1 else -1) * (1 + math.log(c))
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer     # optional dependency
        self._m = SentenceTransformer(model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self._m.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


def make_embedder(name: str) -> Embedder:
    if name == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder()
        except ImportError:
            pass                                                   # graceful fallback
    return HashingEmbedder()
