# 🎓 AI Academy Study Agent

A local, self-reflective AI agent that helps **Ciklum AI Academy participants study the lectures**. It plans the
task, searches the lecture **slides and video recordings**, takes actions with tools (such as saving revision notes
or a quiz), **reviews its own draft** for unsupported claims and missing parts, revises it, and reports how the run
went.

Built for the final assignment of the AI Academy Engineering Track, on top of my HW4 RAG pipeline. It runs fully
locally: no agent framework, no paid API.

## The problem

Each Academy lecture is 40+ minutes of video plus a slide deck. When revising, it is slow to find *where* something
was explained, to check *exactly* what the speaker said, or to turn a lecture into notes and self-test questions.
Many slides are just a title or a diagram, so their content exists **only in the recording**.

The agent works from goals, not just questions:

> *"Compare ChromaDB and Qdrant. Which fits a project with 5 million vectors?"*
> *"Make revision notes on the three chunking strategies and save them as a file."*
> *"Create a 5-question quiz with answers on GraphRAG and save it."*
> *"What exactly did the speaker say about PostgreSQL?"*

Every answer cites its sources, either as a slide number or as a video timestamp.

## Architecture

```mermaid
flowchart LR
    T([Task]) --> P[Plan] --> A{Act:<br/>tool calls}
    A -->|search / excerpt /<br/>save file / …| TL[Tools] --> A
    A -->|draft| R[Self-review:<br/>rule checks + LLM critique]
    R -->|problems + new query| A
    R -->|pass| ANS([Cited answer + self-assessment])
    TL --> H[(Hybrid retrieval:<br/>ChromaDB + BM25)]
```

The full diagram is in [`architecture.mmd`](architecture.mmd).

| Component | Implementation | Code |
|---|---|---|
| **1. Data preparation** | Slides: PyMuPDF with **layout-aware** extraction (side-by-side columns read column by column, tables row by row, repeated footers removed). Recordings: ffmpeg → **faster-whisper** with domain hotwords (so "RAG" is no longer heard as "rock"). Slides are chunked one per slide; speech gets **semantic chunking** at topic shifts. | `pdf_loader.py`, `transcribe.py`, `chunking.py` |
| **Contextualization** | Every chunk gets a context header (lecture, slide or time range), and each recording chunk is **linked to the slide it discusses** by embedding similarity. Speech then carries the slide's vocabulary, and the agent can point from a slide to the moment in the video. | `contextualize.py` |
| **2. RAG pipeline** | `nomic-embed-text` embeddings in **ChromaDB**, plus **BM25** (implemented from scratch) fused with **Reciprocal Rank Fusion**; results can be filtered to slides or recordings. | `retriever.py`, `bm25.py`, `vectorstore.py` |
| **3. Reasoning** | **Plan** step: decomposes the task into sub-questions (JSON-schema output). Then a **ReAct-style loop** with native tool calling and a step budget. Duplicate calls are detected, tool errors are fed back so the model can correct itself, and tool calls written as text are recovered. | `agent.py`, `llm.py` |
| **Reflection** | Before answering, the agent reviews its draft in **two layers**. (1) **Deterministic checks**: every `[S#]` citation must exist, every number must appear in the evidence, a requested file must actually be saved, and the course must have been consulted. (2) An **LLM critique** (JSON schema): are all claims supported, is every part of the task done, and what should be searched to fix gaps. Problems trigger a **revision** with a targeted search. | `reflection.py` |
| **4. Tool calling** | 7 tools: `search_course`, `get_recording_excerpt` (exact quote at a timestamp), `list_course_contents`, `save_study_file`, `list_study_files`, `read_study_file`, `get_agent_profile`. File writes are sandboxed to `outputs/notes/`. | `tools.py` |
| **Self-assessment** | After each run the agent records tools used, LLM calls, time, and self-review scores before and after revision, as one sentence plus a JSON line in `outputs/runs.jsonl`. | `agent.py` |
| **5. Evaluation** | 12 tasks (factual, recording-only, multi-hop, quote, file actions, out-of-scope, self-description). Metrics: key-fact **accuracy**, **tool-choice** accuracy, action completion, citation validity, correct refusals, and **relevance / groundedness / clarity** from a separate, stronger judge model. Run **with and without reflection** to measure its effect. | `evaluate.py`, `eval/tasks.json` |
| **UI** | Streamlit, with a **live trace** of the plan, tool calls, drafts and self-reviews, plus saved study files and run history. A CLI is also included. | `app.py`, `study_agent/__main__.py` |

## Evaluation results

All 12 tasks, run locally on a laptop with `qwen2.5:3b` as the agent, `qwen2.5:7b` as the judge and
`AGENT_MAX_STEPS=3`.

| Metric | Without reflection | With reflection |
|---|---|---|
| Task success rate | 67% | 67% |
| Key-fact accuracy | **65%** | 62% |
| Tool-choice accuracy | 75% | **92%** |
| Relevance (judge, 1–5) | 3.83 | 3.83 |
| Groundedness (judge, 1–5) | 3.92 | **4.25** |
| Clarity (judge, 1–5) | 4.08 | **4.42** |
| Drafts revised | 0% | 58% |
| Avg. self-review gain when revised | – | +0.57 |
| Avg. time per task | **134 s** | 260 s |
| Avg. LLM calls per task | **3.58** | 5.83 |

Reflection improved tool choice, groundedness and clarity. It did not improve overall success or relevance,
key-fact accuracy was slightly lower, and each task took about twice as long. With 12 tasks and one run per
setting, small differences may be noise.

If a draft comes back without citations, the agent makes one extra schema-constrained call to attach a source id
to each claim. This is active in both columns.

## How to review this project

- **Without any models (about 1 minute):** `uv sync`, then `uv run pytest -q`. The tests run the tools, the rule
  checks and the full plan → act → reflect → revise loop against a scripted LLM.
- **Read the evaluation:** per-task results are in [`eval/results/`](eval/results/).
- **Run the agent end to end:** add your own lecture PDFs to `data/pdf/` and follow the Quick start below. The
  evaluation tasks are specific to the Academy lectures, so they need that material to reproduce the numbers.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/), and ffmpeg (only for new recordings).

```bash
uv sync
ollama pull qwen2.5:3b          # agent LLM
ollama pull qwen2.5:7b          # evaluation judge (optional)
ollama pull nomic-embed-text    # embeddings
```

**Course material is not included in this repository** (AI Academy content). Put the lecture PDFs in
`data/pdf/` and the recordings in `data/videos/` (or cached transcripts in `storage/transcripts/`), then:

```bash
uv run python -m study_agent.ingest      # build the knowledge base
uv run streamlit run app.py              # UI at http://localhost:8501
uv run python -m study_agent "Compare ChromaDB and Qdrant and save notes on it"   # CLI
uv run pytest -q                         # 14 offline tests (no LLM needed)
uv run python evaluate.py                # evaluation (with reflection)
uv run python evaluate.py --no-reflection
```

On Windows you can also double-click `start_agent.bat`, which serves the UI at http://localhost:8502.

Settings are environment variables (see `study_agent/config.py`): `AGENT_LLM_MODEL`, `AGENT_MAX_REVISIONS`,
`AGENT_PASS_SCORE`, `AGENT_TOP_K`, and others.

## Design decisions

- **No agent framework.** The whole loop is about 200 lines in `agent.py`, so every decision (planning, tool
  choice, review, revision) is visible and testable. The offline tests drive it with a scripted LLM.
- **Reflection that is not just "the model grading itself".** Small models are lenient self-critics, so the cheap
  deterministic checks catch the most common failures: invented numbers, citations to evidence that doesn't
  exist, and saying "saved" without saving. They also cap the LLM's score.
- **Evidence registry.** Every passage a tool returns gets an id. The answer must cite those ids, which makes
  grounding checkable both at run time and during evaluation.
- **Separate judge.** The evaluation judge (`qwen2.5:7b`) is stronger than, and different from, the agent
  model (`qwen2.5:3b`), so the agent is not grading itself.
- **Fully local.** The data stays private and nothing costs money. The trade-off is speed (see below).

## Limitations

- On a laptop CPU (no GPU), each LLM call takes 10–40 s, so a full agent run takes **1–4 minutes**. The model is
  a single setting: the same code answers in seconds on a GPU.
- A 3B model sometimes mixes up which number belongs to which product. The number check catches invented numbers,
  but not a real number attached to the wrong product; the LLM critique catches some of these.
- The evaluation set is small (12 tasks) and was written by the author, so it measures whether the agent does the
  intended jobs, not how well it generalises.

## Project structure

```
study_agent/
  config.py          settings
  pdf_loader.py      layout-aware slide extraction
  transcribe.py      ffmpeg + faster-whisper (cached)
  chunking.py        slide chunks + semantic transcript chunking
  contextualize.py   context headers, recording-to-slide links
  embeddings.py      Ollama embeddings
  vectorstore.py     ChromaDB
  bm25.py            keyword search (from scratch)
  retriever.py       hybrid retrieval with RRF
  tools.py           the agent's tools + evidence registry
  llm.py             Ollama chat wrapper (tools, JSON schema, usage stats)
  reflection.py      self-review: rule checks + LLM critique
  agent.py           plan → act → reflect → revise → self-assess
  __main__.py        CLI
  ingest.py          builds the knowledge base
app.py               Streamlit UI
evaluate.py          evaluation suite
eval/tasks.json      evaluation tasks
tests/               offline tests
architecture.mmd     architecture diagram
```

---
Created as part of the **Ciklum AI Academy** Engineering Track.
