"""Step 3b: store and search embeddings in a persistent ChromaDB collection."""
from __future__ import annotations

import chromadb
import numpy as np
from chromadb.config import Settings

from . import config


class VectorStore:
    def __init__(self, path=config.CHROMA_DIR, name: str = config.COLLECTION):
        self.name = name
        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))

    @property
    def collection(self):
        # Looked up on every use (cheap): a re-ingest deletes and recreates the collection, and a
        # long-running app (Streamlit) must not keep a handle to the old, deleted one.
        # We compute embeddings ourselves (embedding_function=None) and use cosine similarity.
        return self.client.get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.name)
        except Exception:
            pass

    def add(self, chunks: list[dict], embeddings: np.ndarray, batch: int = 500) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            self.collection.add(
                ids=[c["id"] for c in part],
                documents=[c.get("document", c["text"]) for c in part],  # contextualized text
                metadatas=[c["metadata"] for c in part],
                embeddings=embeddings[i:i + batch].tolist(),
            )

    def query(self, embedding: np.ndarray, k: int = config.TOP_K, where: dict | None = None) -> list[dict]:
        """Cosine top-k; `where` filters on metadata, e.g. {"type": "pdf"} for slides only."""
        res = self.collection.query(query_embeddings=[embedding.tolist()], n_results=k, where=where,
                                    include=["documents", "metadatas", "distances"])
        return [
            {"id": id_, "text": doc, "metadata": meta, "score": 1 - dist}
            for id_, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                            res["metadatas"][0], res["distances"][0])
        ]

    def count(self) -> int:
        return self.collection.count()
