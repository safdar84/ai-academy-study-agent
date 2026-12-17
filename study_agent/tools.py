"""The agent's tools: plain Python functions plus the JSON schemas the LLM sees.

Every passage a tool returns is registered as evidence with an id ([S1], [S2], …). The agent must
cite those ids, and the reflection step checks the citations against this registry.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from . import config
from .chunking import citation_label, fmt_time
from .retriever import HybridRetriever
from .transcribe import load_transcript


@dataclass
class Evidence:
    id: str
    label: str
    text: str
    chunk_id: str


@dataclass
class EvidenceRegistry:
    """Evidence gathered during one agent run; identical chunks keep the same id."""
    items: dict[str, Evidence] = field(default_factory=dict)
    _by_chunk: dict[str, str] = field(default_factory=dict)

    def add(self, chunk_id: str, label: str, text: str) -> Evidence:
        if chunk_id in self._by_chunk:
            return self.items[self._by_chunk[chunk_id]]
        ev = Evidence(f"S{len(self.items) + 1}", label, text, chunk_id)
        self.items[ev.id] = ev
        self._by_chunk[chunk_id] = ev.id
        return ev


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., str]

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def _safe_filename(name: str) -> str:
    """Keep the agent inside outputs/notes: no paths, only a plain .md file name."""
    stem = re.sub(r"\.(md|txt)$", "", name.strip(), flags=re.I)
    stem = re.sub(r"[^A-Za-z0-9 _-]+", "", stem.replace("/", " ").replace("\\", " ")).strip()
    stem = re.sub(r"\s+", "-", stem)[:60].strip("-_").lower()
    return f"{stem or 'study-notes'}.md"


def _parse_time(value: str) -> float:
    """'17:30' -> 1050.0, '1:02:05' -> 3725.0, '95' -> 95.0"""
    parts = [float(p) for p in str(value).strip().split(":")]
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


class Toolbox:
    def __init__(self, retriever: HybridRetriever | None = None, notes_dir=config.NOTES_DIR):
        self.retriever = retriever or HybridRetriever()
        self.notes_dir = notes_dir
        self.evidence = EvidenceRegistry()
        self.saved_files: list[str] = []
        self.tools = {t.name: t for t in self._build()}

    def reset(self) -> None:
        self.evidence = EvidenceRegistry()
        self.saved_files = []

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, arguments: dict | str | None) -> str:
        """Run a tool. Errors are returned as text so the agent can notice and correct them."""
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(self.tools)}."
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                return f"ERROR: arguments for {name} must be a JSON object."
        allowed = set(tool.parameters.get("properties", {}))
        kwargs = {k: v for k, v in (arguments or {}).items() if k in allowed}
        missing = [p for p in tool.parameters.get("required", []) if p not in kwargs]
        if missing:
            return f"ERROR: {name} needs the argument(s): {', '.join(missing)}."
        try:
            return tool.fn(**kwargs)
        except Exception as exc:  # a broken tool call must never crash the agent
            return f"ERROR: {name} failed: {exc}"

    # ------------------------------------------------------------------ tool implementations

    def search_course(self, query: str, source: str = "any") -> str:
        source = source if source in ("any", "slides", "recordings") else "any"
        hits = self.retriever.search(query, config.TOP_K, source=source)
        if not hits:
            return "No matching passages found in the course material."
        blocks = []
        for h in hits:
            ev = self.evidence.add(h["id"], citation_label(h["metadata"]), h["text"])
            blocks.append(f"[{ev.id}] {ev.label}\n{h['text']}")
        return "\n\n".join(blocks)

    def get_recording_excerpt(self, lecture: int, time: str, seconds: int = 90) -> str:
        transcripts = {int(re.match(r"\s*(\d+)", p.stem).group(1)): p
                       for p in config.TRANSCRIPT_DIR.glob("*.json") if re.match(r"\s*\d+", p.stem)}
        if int(lecture) not in transcripts:
            return f"ERROR: no recording for lecture {lecture}. Available lectures: {sorted(transcripts)}."
        t = load_transcript(transcripts[int(lecture)])
        centre = _parse_time(time)
        if centre > t["duration"]:
            return f"ERROR: lecture {lecture} is only {fmt_time(t['duration'])} long."
        half = max(30, min(int(seconds), 300)) / 2
        segs = [s for s in t["segments"] if s["end"] >= centre - half and s["start"] <= centre + half]
        if not segs:
            return "No speech found around that time."
        text = " ".join(f"({fmt_time(s['start'])}) {s['text']}" for s in segs)
        label = f"{config.source_title(t['source'])} @ {fmt_time(segs[0]['start'])}–{fmt_time(segs[-1]['end'])}"
        ev = self.evidence.add(f"excerpt:{lecture}:{segs[0]['start']}", label, text)
        return f"[{ev.id}] {ev.label}\n{text}"

    def list_course_contents(self) -> str:
        lines, chunks = [], self.retriever.all_chunks()
        for source in sorted({c["metadata"]["source"] for c in chunks}):
            items = sorted((c["metadata"] for c in chunks if c["metadata"]["source"] == source),
                           key=lambda m: m.get("page_start", m.get("start", 0)))
            if items[0]["type"] == "pdf":
                lines.append(f"{config.source_title(source)} ({len(items)} content slides):")
                lines += [f"  - slide {m['page_start']}: {m['slide_title']}" for m in items]
            else:
                lines.append(f"{config.source_title(source)} ({fmt_time(items[-1]['end'])} long), "
                             f"topics in order:")
                lines += [f"  - {fmt_time(m['start'])}: {m.get('related_slide_title', '(discussion)')}"
                          for m in items]
        text = "\n".join(lines)
        ev = self.evidence.add("course-contents", "Course contents overview", text)
        return f"[{ev.id}] {ev.label}\n{text}"

    def save_study_file(self, filename: str, content: str) -> str:
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        path = self.notes_dir / _safe_filename(filename)
        path.write_text(content.strip() + "\n", encoding="utf-8")
        self.saved_files.append(path.name)
        return f"Saved {len(content.split())} words to outputs/notes/{path.name}."

    def list_study_files(self) -> str:
        files = sorted(self.notes_dir.glob("*.md")) if self.notes_dir.exists() else []
        if not files:
            return "No study files saved yet."
        return "\n".join(f"- {p.name} ({len(p.read_text(encoding='utf-8').split())} words)" for p in files)

    def read_study_file(self, filename: str) -> str:
        path = self.notes_dir / _safe_filename(filename)
        if not path.exists():
            return f"ERROR: {path.name} does not exist. Use list_study_files to see saved files."
        text = path.read_text(encoding="utf-8")[:6000]
        ev = self.evidence.add(f"file:{path.name}", f"Study file {path.name}", text)
        return f"[{ev.id}] {ev.label}\n{text}"

    def get_agent_profile(self) -> str:
        ev = self.evidence.add("agent-profile", "Agent profile", self._profile_text())
        return f"[{ev.id}] {ev.label}\n{ev.text}"

    def _profile_text(self) -> str:
        return (
            "Name: AI Academy Study Agent. Built as the final assignment of the Ciklum AI Academy "
            "Engineering Track.\n"
            "Purpose: helps Academy participants study the lectures (RAG Intro, Databases for GenAI): "
            "answers questions with citations to slides and video timestamps, compares concepts, "
            "writes revision notes and quizzes and saves them as files.\n"
            "How it works: plans the task, calls tools (hybrid search over slides and lecture "
            "transcripts, exact recording excerpts, a file tool), drafts an answer, then reviews its own "
            "draft for unsupported claims and missing parts and revises it when needed.\n"
            "Data preparation: slide text extracted with PyMuPDF (layout-aware), lectures transcribed "
            "with faster-whisper, semantic chunking, context headers linking recordings to slides.\n"
            f"Stack: Python, Ollama ({config.LLM_MODEL}, {config.EMBED_MODEL}), ChromaDB, BM25, Streamlit; "
            "no agent framework and no paid API: everything runs locally on a laptop.\n"
            "Evaluation: task suite measuring tool-choice accuracy, key-fact recall, groundedness "
            "(LLM judge) and the gain from self-reflection."
        )

    def _build(self) -> list[Tool]:
        return [
            Tool("search_course",
                 "Search the lecture slides and lecture recordings (hybrid keyword + semantic search). "
                 "Returns numbered passages [S1], [S2]… to cite. Call it once per distinct sub-question; "
                 "use a specific query, e.g. 'Qdrant performance 50 million vectors'.",
                 {"type": "object", "properties": {
                     "query": {"type": "string", "description": "What to look for"},
                     "source": {"type": "string", "enum": ["any", "slides", "recordings"],
                                "description": "Restrict to slides or recordings; default any"}},
                  "required": ["query"]},
                 self.search_course),
            Tool("get_recording_excerpt",
                 "Get the exact words spoken in a lecture recording around a timestamp. Use it to quote "
                 "the speaker or when the user asks what was said at a specific time.",
                 {"type": "object", "properties": {
                     "lecture": {"type": "integer", "description": "1 = RAG Intro, 2 = Databases for GenAI"},
                     "time": {"type": "string", "description": "Timestamp like '17:30'"},
                     "seconds": {"type": "integer", "description": "Window length in seconds, default 90"}},
                  "required": ["lecture", "time"]},
                 self.get_recording_excerpt),
            Tool("list_course_contents",
                 "List all lectures, their slide titles and the topics of each recording in order. Use it "
                 "for overview questions (what does the course cover?) or to plan a study session.",
                 {"type": "object", "properties": {}},
                 self.list_course_contents),
            Tool("save_study_file",
                 "Save study material (revision notes, a quiz, a summary) as a Markdown file for the user. "
                 "Only call it when the user asks to save, create a file, or make notes/quiz to keep.",
                 {"type": "object", "properties": {
                     "filename": {"type": "string", "description": "Short file name, e.g. 'chunking-notes'"},
                     "content": {"type": "string", "description": "Full Markdown content, with citations"}},
                  "required": ["filename", "content"]},
                 self.save_study_file),
            Tool("list_study_files", "List the study files saved earlier.",
                 {"type": "object", "properties": {}}, self.list_study_files),
            Tool("read_study_file", "Read a study file saved earlier (e.g. to quiz the user on their notes).",
                 {"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]},
                 self.read_study_file),
            Tool("get_agent_profile",
                 "Facts about this agent itself: purpose, architecture, tools, stack. Use it when asked "
                 "about yourself, e.g. to write a post describing what you are and how you were built.",
                 {"type": "object", "properties": {}}, self.get_agent_profile),
        ]
