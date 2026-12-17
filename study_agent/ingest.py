"""Data preparation: slides + recordings -> clean text -> chunks -> contextualized chunks -> ChromaDB.

    uv run python -m study_agent.ingest               # cached transcripts are reused
    uv run python -m study_agent.ingest --retranscribe

Recordings are only needed if no transcript is cached for them in storage/transcripts/.
"""
from __future__ import annotations

import argparse
import json
import time

from . import config
from .chunking import chunk_pdf_pages, chunk_transcript
from .contextualize import contextualize
from .embeddings import Embedder
from .pdf_loader import load_pdf
from .transcribe import Transcriber, load_transcript
from .vectorstore import VectorStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retranscribe", action="store_true")
    args = ap.parse_args()
    config.ensure_dirs()
    started = time.time()

    # 1. Load: slides, cached transcripts, and transcribe any recording that has no transcript yet
    pdfs = sorted(config.PDF_DIR.glob("*.pdf"))
    pages = [page for pdf in pdfs for page in load_pdf(pdf)]
    print(f"Slides: {len(pdfs)} PDF(s), {len(pages)} pages")

    media = sorted(p for p in config.VIDEO_DIR.iterdir() if p.suffix.lower() in config.MEDIA_EXTENSIONS)
    transcriber = Transcriber()
    for m in media:
        transcriber.transcribe(m, force=args.retranscribe)
    transcripts = [load_transcript(p) for p in sorted(config.TRANSCRIPT_DIR.glob("*.json"))]
    print(f"Recordings: {len(transcripts)} transcript(s)")
    if not pages and not transcripts:
        raise SystemExit(f"No input. Put PDFs in {config.PDF_DIR} and recordings in {config.VIDEO_DIR}.")

    # 2. Chunk
    embedder = Embedder()
    chunks = chunk_pdf_pages(pages)
    for t in transcripts:
        chunks += chunk_transcript(t, embedder)
    print(f"Chunks: {len(chunks)}")

    # 3. Contextualize (headers + recording-to-slide links)
    contextualize(chunks, embedder)
    linked = sum("related_slide" in c["metadata"] for c in chunks)
    print(f"Linked {linked} recording chunks to the slide they discuss")
    with config.CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 4. Embed + store
    vectors = embedder.embed_documents([c["document"] for c in chunks])
    store = VectorStore()
    store.reset()
    store.add(chunks, vectors)
    print(f"Indexed {store.count()} chunks in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
