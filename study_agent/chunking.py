"""Step 2: split slides and transcripts into semantically meaningful chunks.

* Slides: one slide is already a coherent unit, so each page becomes a chunk; very short slides
  (title/section slides) are merged into the following slide so they still carry content.
* Transcripts: speech has no paragraphs. We rebuild sentences from Whisper segments, embed a
  small window around every sentence, and start a new chunk where the meaning shifts most
  (semantic chunking), within min/max size limits and with one sentence of overlap.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import config
from .embeddings import Embedder


def _words(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------- slides

def chunk_pdf_pages(pages: list[dict]) -> list[dict]:
    """One chunk per slide. Title-only slides (section dividers, or image slides whose content is
    only spoken in the recording) are skipped: merging them into a neighbouring slide attaches the
    title to unrelated content, and on their own they would take a retrieval slot with no content."""
    return [
        {
            "id": f"pdf:{p['source']}:p{p['page']}",
            "text": p["text"],
            "metadata": {"type": "pdf", "source": p["source"], "page_start": p["page"], "page_end": p["page"],
                         "slide_title": p["text"].splitlines()[0][:120]},
        }
        for p in pages if _words(p["text"]) >= config.PDF_MIN_WORDS
    ]


# ---------------------------------------------------------------- transcripts

@dataclass
class Sentence:
    text: str
    start: float
    end: float


_SENTENCE_END = re.compile(r"[.!?…][\"')\]]*$")


def segments_to_sentences(segments: list[dict], max_words: int = 60) -> list[Sentence]:
    """Whisper segments often cut sentences in half; glue them back into sentence-like units."""
    sentences, buf, start = [], [], None
    for seg in segments:
        if start is None:
            start = seg["start"]
        buf.append(seg["text"])
        text = " ".join(buf)
        if _SENTENCE_END.search(seg["text"]) or _words(text) >= max_words:
            sentences.append(Sentence(text, start, seg["end"]))
            buf, start = [], None
    if buf:
        sentences.append(Sentence(" ".join(buf), start, segments[-1]["end"]))
    return sentences


def chunk_transcript(transcript: dict, embedder: Embedder,
                     min_words: int = config.TRANSCRIPT_MIN_WORDS,
                     max_words: int = config.TRANSCRIPT_MAX_WORDS,
                     percentile: int = config.TRANSCRIPT_BREAK_PERCENTILE) -> list[dict]:
    sents = segments_to_sentences(transcript["segments"])
    if not sents:
        return []
    n = len(sents)

    # Embed each sentence together with its neighbours: single sentences of speech are too
    # noisy to compare, a 3-sentence window gives a stable "what is being talked about here".
    windows = [" ".join(s.text for s in sents[max(0, i - 1):i + 2]) for i in range(n)]
    emb = embedder.embed_documents(windows)
    distance = 1 - np.sum(emb[:-1] * emb[1:], axis=1)  # distance between sentence i and i+1
    threshold = np.percentile(distance, percentile) if len(distance) else 1.0

    chunks, current, size = [], [], 0
    for i, s in enumerate(sents):
        current.append(s)
        size += _words(s.text)
        topic_shift = i < n - 1 and distance[i] >= threshold
        next_too_big = i < n - 1 and size + _words(sents[i + 1].text) > max_words
        if i == n - 1 or next_too_big or (topic_shift and size >= min_words):
            chunks.append(_transcript_chunk(transcript["source"], len(chunks), current))
            if i < n - 1:
                # one sentence of overlap keeps context across the boundary
                # (except at a topic shift, where the previous sentence belongs to the old topic)
                current = [] if topic_shift else [current[-1]]
                size = sum(_words(x.text) for x in current)
    return chunks


def _transcript_chunk(source: str, index: int, sents: list[Sentence]) -> dict:
    return {
        "id": f"audio:{source}:{index}",
        "text": " ".join(s.text for s in sents),
        "metadata": {"type": "transcript", "source": source,
                     "start": float(sents[0].start), "end": float(sents[-1].end)},
    }


# ---------------------------------------------------------------- citations

def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def citation_label(metadata: dict) -> str:
    """'Lecture 2 slides: Databases for GenAI, slide 9' or 'Lecture 2 recording: … @ 12:57–14:36'."""
    title = config.source_title(metadata["source"])
    if metadata["type"] == "pdf":
        a, b = metadata["page_start"], metadata["page_end"]
        return f"{title}, slide {a}" + (f"–{b}" if b != a else "")
    return f"{title} @ {fmt_time(metadata['start'])}–{fmt_time(metadata['end'])}"
