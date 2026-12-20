from __future__ import annotations

import math
from collections import Counter, defaultdict

from tgrag.utils.text import tokens


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._tf = [Counter(tokens(t)) for t in texts]
        self._len = [sum(c.values()) for c in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        self._postings: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(self._tf):
            for term in c:
                self._postings[term].append(i)
        n = len(texts)
        self._idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()}

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokens(query)):
            for i in self._postings.get(term, ()):
                tf = self._tf[i][term]
                denom = tf + self.k1 * (1 - self.b + self.b * self._len[i] / (self._avg or 1))
                scores[i] += self._idf[term] * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
