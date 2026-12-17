"""Offline tests: no Ollama, no vector DB. Run with:  uv run pytest -q"""
from pathlib import Path

from study_agent.agent import StudyAgent
from study_agent.bm25 import BM25
from study_agent.contextualize import lecture_key
from study_agent.llm import LLMReply, ToolCall, Usage, parse_text_tool_calls
from study_agent.reflection import deterministic_checks
from study_agent.tools import EvidenceRegistry, Toolbox, _parse_time, _safe_filename


# ---------------------------------------------------------------- fakes

class FakeRetriever:
    def search(self, query, k=3, source="any"):
        return [{"id": "pdf:Databases for GenAI.pdf:p9",
                 "text": "Qdrant: Rust-based, 626 QPS at 99.5% recall (1M vectors).",
                 "metadata": {"type": "pdf", "source": "Databases for GenAI.pdf", "page_start": 9,
                              "page_end": 9, "slide_title": "From MVP to Scale"}}]

    def all_chunks(self):
        return []


class ScriptedLLM:
    """Replays a fixed script of replies: tests the agent's control flow deterministically."""
    model = "scripted"

    def __init__(self, act_replies, reviews):
        self.act_replies, self.reviews = list(act_replies), list(reviews)
        self.usage = Usage()

    def chat(self, messages, tools=None, schema=None, max_tokens=700, purpose="chat"):
        self.usage.calls += 1
        return self.act_replies.pop(0)

    def json(self, messages, schema, max_tokens=500, purpose="json"):
        self.usage.calls += 1
        if purpose == "plan":
            return {"steps": ["Search for Qdrant", "Answer"], "tools": ["search_course"]}
        return self.reviews.pop(0)


def toolbox(tmp_path: Path) -> Toolbox:
    return Toolbox(retriever=FakeRetriever(), notes_dir=tmp_path)


# ---------------------------------------------------------------- tools

def test_filenames_stay_inside_notes_folder():
    assert _safe_filename("../../Windows/system32/evil") == "windows-system32-evil.md"
    assert _safe_filename("Chunking Notes.md") == "chunking-notes.md"
    assert _safe_filename("???") == "study-notes.md"


def test_tool_errors_are_returned_not_raised(tmp_path):
    tb = toolbox(tmp_path)
    assert tb.call("delete_everything", {}).startswith("ERROR: unknown tool")
    assert tb.call("search_course", {}).startswith("ERROR: search_course needs")
    assert tb.call("search_course", "{not json").startswith("ERROR")
    assert tb.call("read_study_file", {"filename": "missing"}).startswith("ERROR")


def test_search_registers_citable_evidence(tmp_path):
    tb = toolbox(tmp_path)
    out = tb.call("search_course", {"query": "qdrant"})
    assert out.startswith("[S1] Lecture 2 slides: Databases for GenAI, slide 9")
    tb.call("search_course", {"query": "qdrant again"})
    assert list(tb.evidence.items) == ["S1"]  # same chunk keeps the same id


def test_save_and_read_study_file(tmp_path):
    tb = toolbox(tmp_path)
    assert "chunking-notes.md" in tb.call("save_study_file", {"filename": "chunking notes", "content": "# Notes"})
    assert (tmp_path / "chunking-notes.md").exists()
    assert "# Notes" in tb.call("read_study_file", {"filename": "chunking notes"})


def test_parse_time():
    assert _parse_time("17:30") == 1050
    assert _parse_time("1:02:05") == 3725


def test_text_tool_calls_are_recovered():
    calls = parse_text_tool_calls('<tool_call>{"name": "search_course", "arguments": {"query": "x"}}</tool_call>',
                                  {"search_course"})
    assert calls[0].name == "search_course" and calls[0].arguments == {"query": "x"}
    assert parse_text_tool_calls('{"name": "rm_rf", "arguments": {}}', {"search_course"}) == []


# ---------------------------------------------------------------- data prep / retrieval

def test_recordings_pair_with_their_slides():
    assert lecture_key("2 part Databases for GenAI.mp4") == lecture_key("Databases for GenAI.pdf")
    assert lecture_key("1 part. RAG Intro") == lecture_key("RAG Intro.pdf")


def test_bm25_prefers_exact_terms():
    bm = BM25(["qdrant is written in rust", "chroma is embedded", "postgres has pgvector"])
    assert bm.top("which database uses rust", 1)[0][0] == 0


# ---------------------------------------------------------------- reflection checks

def evidence_with(text: str) -> EvidenceRegistry:
    reg = EvidenceRegistry()
    reg.add("c1", "Lecture 2 slides, slide 9", text)
    return reg


def test_flags_invented_numbers_and_bad_citations():
    ev = evidence_with("Qdrant handles 626 QPS at 1M vectors.")
    problems, checks = deterministic_checks("How fast is Qdrant?", "Qdrant does 112 QPS [S1] [S4].",
                                            ev, [{"tool": "search_course"}], [])
    assert checks["unsupported_numbers"] == ["112"]
    assert checks["invalid_citations"] == ["S4"]
    assert len(problems) == 2


def test_supported_answer_passes_checks():
    ev = evidence_with("Qdrant handles 626 QPS at 1M vectors.")
    problems, _ = deterministic_checks("How fast is Qdrant?", "1. Qdrant handles 626 QPS [S1].",
                                       ev, [{"tool": "search_course"}], [])
    assert problems == []


def test_missing_requested_file_is_flagged():
    ev = evidence_with("Fixed-size, semantic and recursive chunking.")
    problems, _ = deterministic_checks("Make notes and save them", "Notes: fixed, semantic [S1]",
                                       ev, [{"tool": "search_course"}], [])
    assert any("save_study_file" in p for p in problems)


def test_refusal_without_citations_is_fine():
    problems, _ = deterministic_checks("What about Kubernetes?",
                                       "I could not find Kubernetes in the course material.",
                                       evidence_with("unrelated"), [{"tool": "search_course"}], [])
    assert problems == []


# ---------------------------------------------------------------- agent loop

def test_agent_revises_after_failed_review(tmp_path, monkeypatch):
    monkeypatch.setattr("study_agent.config.RUNS_FILE", tmp_path / "runs.jsonl")
    llm = ScriptedLLM(
        act_replies=[
            LLMReply("", [ToolCall("search_course", {"query": "Qdrant speed"})], 0.1),
            LLMReply("Qdrant does 112 QPS [S1].", [], 0.1),          # wrong number
            LLMReply("Qdrant does 626 QPS at 1M vectors [S1].", [], 0.1),  # fixed
        ],
        reviews=[{"supported": False, "complete": True, "problems": ["Wrong number"], "search_query": "",
                  "score": 2},
                 {"supported": True, "complete": True, "problems": [], "search_query": "", "score": 5}])
    agent = StudyAgent(llm=llm, toolbox=toolbox(tmp_path), max_revisions=1)
    r = agent.run("How fast is Qdrant?")
    assert r.answer.startswith("Qdrant does 626")
    assert r.metrics["revised"] and r.metrics["first_score"] <= 3 and r.metrics["final_score"] == 5
    assert [e["kind"] for e in r.trace].count("reflection") == 2
    assert r.evidence[0]["id"] == "S1"
    assert (tmp_path / "runs.jsonl").exists()


def test_agent_without_reflection_answers_first_draft(tmp_path, monkeypatch):
    monkeypatch.setattr("study_agent.config.RUNS_FILE", tmp_path / "runs.jsonl")
    llm = ScriptedLLM([LLMReply("", [ToolCall("search_course", {"query": "q"})], 0.1),
                       LLMReply("Answer [S1].", [], 0.1)], [])
    r = StudyAgent(llm=llm, toolbox=toolbox(tmp_path), reflect=False).run("q?")
    assert r.answer == "Answer [S1]." and r.metrics["attempts"] == 1 and r.metrics["final_score"] is None
