"""Data contextualization: make every chunk self-describing before it is embedded.

A raw chunk such as "for one million, it's 626 queries per second" means little on its own. We add:

1. A context header naming the lecture, the kind of source and the location (slide number or
   time range), so both the retriever and the LLM know where a passage comes from.
2. A cross-modal link: each recording chunk is aligned to the slide of the same lecture it discusses
   (embedding similarity + the constraint that the speaker moves through the deck in order), and
   that slide's title is added to its header. Speech then carries
   the vocabulary of the slide it explains, and the agent can point from a slide to the moment in
   the video where it is discussed.

This is a lightweight, LLM-free variant of "contextual retrieval" (prepending context to chunks).
"""
from __future__ import annotations

import re

import numpy as np

from . import config
from .chunking import fmt_time
from .embeddings import Embedder

LINK_THRESHOLD = 0.55  # minimum cosine similarity for a recording chunk to be linked to a slide


def lecture_key(source: str) -> str:
    """Pair recordings with their slides: '2 part Databases for GenAI.mp4' and 'Databases for GenAI.pdf'
    both map to 'databases for genai'."""
    stem = re.sub(r"\.(pdf|mp4|mkv|mov|webm|avi|m4a|mp3|wav|flac|ogg)$", "", source, flags=re.I)
    return re.sub(r"^\d+\s*part\.?\s*", "", stem).strip().lower()


def monotonic_alignment(sim: np.ndarray) -> list[int]:
    """Best slide per chunk such that the slide index never decreases over time.

    sim[i, j] = similarity of chunk i (in time order) to slide j (in deck order). Dynamic programming:
    best[i, j] = sim[i, j] + max(best[i-1, :j+1]). Matching each chunk on its own fails on intros and
    Q&A, where every slide looks about equally similar; the speaker's slide order fixes most of those.
    """
    n, m = sim.shape
    best = np.full((n, m), -np.inf)
    back = np.zeros((n, m), dtype=int)
    best[0] = sim[0]
    for i in range(1, n):
        run_arg = np.zeros(m, dtype=int)  # argmax of best[i-1, :j+1] for every j
        for j in range(1, m):
            run_arg[j] = j if best[i - 1, j] > best[i - 1, run_arg[j - 1]] else run_arg[j - 1]
        best[i] = sim[i] + best[i - 1, run_arg]
        back[i] = run_arg
    path = [int(np.argmax(best[-1]))]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return path[::-1]


def link_recordings_to_slides(chunks: list[dict], embedder: Embedder) -> None:
    """Adds related_slide / related_slide_title / related_slide_score to recording chunks (in place)."""
    slides = [c for c in chunks if c["metadata"]["type"] == "pdf"]
    speech = [c for c in chunks if c["metadata"]["type"] == "transcript"]
    if not slides or not speech:
        return
    for key in {lecture_key(c["metadata"]["source"]) for c in speech}:
        deck = sorted((s for s in slides if lecture_key(s["metadata"]["source"]) == key),
                      key=lambda s: s["metadata"]["page_start"])
        talk = sorted((c for c in speech if lecture_key(c["metadata"]["source"]) == key),
                      key=lambda c: c["metadata"]["start"])
        if not deck:
            continue
        sim = embedder.embed_documents([c["text"] for c in talk]) @ embedder.embed_documents(
            [s["text"] for s in deck]).T
        for i, (chunk, j) in enumerate(zip(talk, monotonic_alignment(sim))):
            if sim[i, j] >= LINK_THRESHOLD:
                meta = deck[j]["metadata"]
                chunk["metadata"].update(related_slide=meta["page_start"], related_slide_title=meta["slide_title"],
                                         related_slide_score=round(float(sim[i, j]), 3))


def context_header(metadata: dict) -> str:
    title = config.source_title(metadata["source"])
    if metadata["type"] == "pdf":
        return f"[{title} | slide {metadata['page_start']}: {metadata['slide_title']}]"
    header = f"[{title} | {fmt_time(metadata['start'])}–{fmt_time(metadata['end'])}"
    if "related_slide" in metadata:
        header += f" | discusses slide {metadata['related_slide']}: {metadata['related_slide_title']}"
    return header + "]"


def contextualize(chunks: list[dict], embedder: Embedder) -> list[dict]:
    """Returns the chunks with 'document' = context header + text (what is embedded and stored)."""
    link_recordings_to_slides(chunks, embedder)
    for c in chunks:
        c["document"] = f"{context_header(c['metadata'])}\n{c['text']}"
    return chunks
