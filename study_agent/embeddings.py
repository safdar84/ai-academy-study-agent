"""Step 3a: turn text into vectors with a local embedding model served by Ollama."""
from __future__ import annotations

import numpy as np
import ollama

from . import config


class Embedder:
    def __init__(self, model: str = config.EMBED_MODEL, batch_size: int = 32):
        self.model = model
        self.batch_size = batch_size
        self.client = ollama.Client(host=config.OLLAMA_HOST)
        # nomic-embed-text is trained with task prefixes; using them noticeably improves retrieval.
        nomic = "nomic" in model
        self.doc_prefix = "search_document: " if nomic else ""
        self.query_prefix = "search_query: " if nomic else ""

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embed(model=self.model, input=texts[i:i + self.batch_size])
            vectors.extend(resp["embeddings"])
        arr = np.asarray(vectors, dtype=np.float32)
        return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)  # unit length

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]
