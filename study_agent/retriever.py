"""Hybrid retrieval: ChromaDB vector search + BM25 keyword search, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

from . import config
from .bm25 import BM25
from .embeddings import Embedder
from .vectorstore import VectorStore

SOURCE_FILTERS = {"any": None, "slides": {"type": "pdf"}, "recordings": {"type": "transcript"}}


class HybridRetriever:
    def __init__(self, store: VectorStore | None = None, embedder: Embedder | None = None):
        self.store = store or VectorStore()
        self.embedder = embedder or Embedder()
        self._bm25, self._corpus, self._size = None, [], -1

    def _keyword_index(self):
        size = self.store.count()
        if size != self._size:  # rebuild only if the collection changed (e.g. after re-ingesting)
            data = self.store.collection.get(include=["documents", "metadatas"])
            self._corpus = [{"id": i, "text": d, "metadata": m}
                            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]
            self._bm25 = BM25([c["text"] for c in self._corpus])
            self._size = size
        return self._bm25, self._corpus

    def all_chunks(self) -> list[dict]:
        return self._keyword_index()[1]

    def search(self, query: str, k: int = config.TOP_K, source: str = "any") -> list[dict]:
        where = SOURCE_FILTERS.get(source)
        vector_hits = self.store.query(self.embedder.embed_query(query), config.CANDIDATES, where=where)
        bm25, corpus = self._keyword_index()
        allowed = (lambda m: True) if where is None else (lambda m: m["type"] == where["type"])

        fused: dict[str, dict] = {}
        for rank, h in enumerate(vector_hits):
            fused[h["id"]] = {**h, "rrf": 1 / (61 + rank), "via": "vector"}
        keyword_rank = 0
        for idx, _ in bm25.top(query, len(corpus)):
            c = corpus[idx]
            if not allowed(c["metadata"]):
                continue
            if keyword_rank >= config.CANDIDATES:
                break
            if c["id"] in fused:
                fused[c["id"]]["rrf"] += 1 / (61 + keyword_rank)
                fused[c["id"]]["via"] = "vector+keyword"
            else:
                fused[c["id"]] = {**c, "score": None, "rrf": 1 / (61 + keyword_rank), "via": "keyword"}
            keyword_rank += 1
        return sorted(fused.values(), key=lambda h: -h["rrf"])[:k]
