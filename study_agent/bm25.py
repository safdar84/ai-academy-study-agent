"""BM25 keyword search, implemented from scratch (Okapi BM25).

Vector search finds text with the same *meaning*; BM25 finds text with the same *words*. It catches
exact terms, names and acronyms (Qdrant, HNSW, pgvector) that embeddings can blur.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOPWORDS = set("""a an and are as at be but by can do does for from has have how i if in into is it its
of on or our so such that the their them then there these they this to was we what when where which while
who why will with you your about would should could also just like not no yes""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(term for c in self.docs for term in c)
        n = len(self.docs)
        # BM25 idf with +1 so that very common terms never get a negative weight
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        out = []
        for counts, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                tf = counts.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    s += self.idf.get(t, 0.0) * tf * (self.k1 + 1) / norm
            out.append(s)
        return out

    def top(self, query: str, n: int) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: -x[1])
        return [(i, s) for i, s in ranked[:n] if s > 0]
