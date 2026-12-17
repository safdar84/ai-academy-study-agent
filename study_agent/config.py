"""Central configuration. Every setting can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- inputs (course material, not in git)
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdf"
VIDEO_DIR = DATA_DIR / "videos"
MEDIA_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4a", ".mp3", ".wav", ".flac", ".ogg"}

# Human-readable names for the sources, used in context headers and citations
SOURCE_TITLES = {
    "RAG Intro.pdf": "Lecture 1 slides: RAG Intro",
    "Databases for GenAI.pdf": "Lecture 2 slides: Databases for GenAI",
    "1 part. RAG Intro": "Lecture 1 recording: RAG Intro",
    "2 part Databases for GenAI": "Lecture 2 recording: Databases for GenAI",
}

# ---------------------------------------------------------------- generated artefacts (not in git)
STORAGE_DIR = ROOT / "storage"
AUDIO_DIR = STORAGE_DIR / "audio"
TRANSCRIPT_DIR = STORAGE_DIR / "transcripts"
CHUNKS_FILE = STORAGE_DIR / "chunks.jsonl"
CHROMA_DIR = STORAGE_DIR / "chroma"
OUTPUTS_DIR = ROOT / "outputs"
NOTES_DIR = OUTPUTS_DIR / "notes"            # files the agent writes with the save_study_file tool
RUNS_FILE = OUTPUTS_DIR / "runs.jsonl"       # one self-assessment record per agent run

# ---------------------------------------------------------------- models (all local through Ollama)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.getenv("AGENT_LLM_MODEL", "qwen2.5:3b")
JUDGE_MODEL = os.getenv("AGENT_JUDGE_MODEL", "qwen2.5:7b")  # evaluation only: a stronger, separate judge
EMBED_MODEL = os.getenv("AGENT_EMBED_MODEL", "nomic-embed-text")
LLM_CONTEXT_TOKENS = int(os.getenv("AGENT_NUM_CTX", "8192"))
LLM_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.1"))

# Speech-to-text (only needed if new recordings are added)
WHISPER_MODEL = os.getenv("AGENT_WHISPER_MODEL", "small")
WHISPER_LANGUAGE = os.getenv("AGENT_WHISPER_LANGUAGE") or None
WHISPER_HOTWORDS = os.getenv("AGENT_WHISPER_HOTWORDS", (
    "RAG, retrieval-augmented generation, LLM, chunking, embeddings, vector database, ChromaDB, Qdrant, "
    "Milvus, Pinecone, pgvector, PostgreSQL, LangChain, LlamaIndex, LangGraph, LangSmith, HNSW, BM25, "
    "reranker, GraphRAG, ColPali, MTEB, Ollama, agentic, Neo4j, TigerGraph, ArangoDB, FalkorDB, Amazon Neptune"))
# The same domain vocabulary corrects OCR of product logos on slides ("drant" -> "Qdrant").
DOMAIN_TERMS = [t.strip() for t in WHISPER_HOTWORDS.split(",") if t.strip()]
OCR_SLIDE_IMAGES = os.getenv("AGENT_OCR_IMAGES", "1") == "1"   # read text inside slide images (logos, diagrams)

# ---------------------------------------------------------------- chunking
PDF_MIN_WORDS = 8
TRANSCRIPT_MIN_WORDS = 120
TRANSCRIPT_MAX_WORDS = 350
TRANSCRIPT_BREAK_PERCENTILE = 80

# ---------------------------------------------------------------- retrieval
COLLECTION = "study_agent"
TOP_K = int(os.getenv("AGENT_TOP_K", "3"))
CANDIDATES = 20  # per retrieval method, before reciprocal rank fusion

# ---------------------------------------------------------------- agent behaviour
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "6"))          # tool-calling rounds per attempt
MAX_REVISIONS = int(os.getenv("AGENT_MAX_REVISIONS", "1"))  # self-correction rounds after reflection
REFLECTION_PASS_SCORE = int(os.getenv("AGENT_PASS_SCORE", "4"))  # 1-5; below this the agent revises


def ensure_dirs() -> None:
    for d in (PDF_DIR, VIDEO_DIR, AUDIO_DIR, TRANSCRIPT_DIR, CHROMA_DIR, NOTES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def source_title(source: str) -> str:
    """'2 part Databases for GenAI.mp4' -> 'Lecture 2 recording: Databases for GenAI'."""
    return SOURCE_TITLES.get(source) or SOURCE_TITLES.get(Path(source).stem) or Path(source).stem
