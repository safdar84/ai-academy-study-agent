"""The agent loop: plan -> act (tool calls) -> draft -> reflect -> revise -> answer -> self-assess.

No agent framework: the whole control flow is in this file, so every decision is inspectable.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from . import config
from .llm import LLM
from .reflection import REFUSAL, Review, review_draft, revision_message
from .tools import Toolbox

SYSTEM_PROMPT = """You are the AI Academy Study Agent. You help a student learn the content of two lectures of the \
Ciklum AI Academy: Lecture 1 "RAG Intro" and Lecture 2 "Databases for GenAI" (slides and recordings).

How you work:
- Gather evidence with tools before answering. Never answer questions about the course from memory.
- Split multi-part tasks into sub-questions and call search_course once per sub-question with a specific query.
- Cite the evidence id after each claim, like [S2]. Only state facts that appear in the evidence.
- If the course material does not cover something, say so plainly instead of guessing.
- Only save a file when the student asks for one; put the complete content (with citations) in the file \
and tell the student the file name.
- Final answer: clear, concise Markdown.

Your plan for this task:
{plan}"""

# Small models write citations as (S1), [S1, S2] or [s1]; everything downstream expects [S1] [S2].
_CITATION_GROUP = re.compile(r"[\[(]\s*(S\d+(?:\s*(?:,|;|and)\s*S\d+)*)\s*[\])]", re.I)


def normalise_citations(text: str) -> str:
    return _CITATION_GROUP.sub(
        lambda m: " ".join(f"[{i.upper()}]" for i in re.findall(r"S\d+", m.group(1), re.I)), text)


CITE_REMINDER = ("\n\n(When you answer, end every factual sentence with the id of the passage it comes from, "
                 "in square brackets. Example: Qdrant is written in Rust [S1].)")

CITE_PROMPT = """Rewrite the draft answer as a list of claims that answer the task. For each claim give the id of \
the ONE passage that states it. Leave out any claim that no passage states. Never move a fact from one product to another.

TASK: {task}

PASSAGES:
{evidence}

DRAFT:
{draft}"""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5},
        "tools": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["steps", "tools"],
}

PLAN_PROMPT = """Plan how to complete this study task. Available tools:
{tools}

Task: {task}

Return 1-5 short steps (decompose multi-part tasks into sub-questions, one search per sub-question) and the \
tools you expect to use."""


@dataclass
class RunResult:
    task: str
    answer: str
    plan: list[str]
    drafts: list[dict]               # each draft with its review
    tool_calls: list[dict]
    evidence: list[dict]             # evidence the final answer cites
    saved_files: list[str]
    metrics: dict
    self_assessment: str
    trace: list[dict] = field(default_factory=list)


class StudyAgent:
    def __init__(self, llm: LLM | None = None, toolbox: Toolbox | None = None, reflect: bool = True,
                 max_steps: int = config.MAX_STEPS, max_revisions: int = config.MAX_REVISIONS,
                 pass_score: int = config.REFLECTION_PASS_SCORE,
                 on_event: Callable[[str, dict], None] | None = None):
        self.llm = llm or LLM()
        self.toolbox = toolbox or Toolbox()
        self.reflect = reflect
        self.max_steps = max_steps
        self.max_revisions = max_revisions
        self.pass_score = pass_score
        self.on_event = on_event

    # ------------------------------------------------------------------ helpers

    def _emit(self, trace: list, kind: str, **data) -> None:
        event = {"kind": kind, "t": round(time.time() - self._started, 1), **data}
        trace.append(event)
        if self.on_event:
            self.on_event(kind, event)

    def _plan(self, task: str) -> list[str]:
        tools = "\n".join(f"- {t.name}: {t.description.split('.')[0]}" for t in self.toolbox.tools.values())
        plan = self.llm.json([{"role": "user", "content": PLAN_PROMPT.format(tools=tools, task=task)}],
                             PLAN_SCHEMA, max_tokens=220, purpose="plan")
        steps = [s for s in plan.get("steps", []) if isinstance(s, str) and s.strip()]
        return steps or ["Search the course material for the task", "Answer with citations"]

    def _act(self, messages: list[dict], trace: list, tool_calls: list[dict], seen: set) -> str:
        """Let the model call tools until it writes an answer (or the step budget runs out)."""
        schemas = self.toolbox.schemas()
        for _ in range(self.max_steps):
            reply = self.llm.chat(messages, tools=schemas, purpose="act")
            if not reply.tool_calls:
                if reply.content:
                    return reply.content
                messages.append({"role": "user", "content": "Write your answer now."})
                continue
            messages.append({"role": "assistant", "content": reply.content,
                             "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}}
                                            for c in reply.tool_calls]})
            for call in reply.tool_calls:
                key = (call.name, json.dumps(call.arguments, sort_keys=True))
                self._emit(trace, "tool_call", tool=call.name, arguments=call.arguments)
                if key in seen:
                    result = ("You already made this exact call; its result is above. Use it, or try a "
                              "different query.")
                else:
                    seen.add(key)
                    result = self.toolbox.call(call.name, call.arguments)
                tool_calls.append({"tool": call.name, "arguments": call.arguments,
                                   "ok": not result.startswith("ERROR")})
                self._emit(trace, "tool_result", tool=call.name, result=result)
                if call.name == "search_course" and result.startswith("[S"):
                    result += CITE_REMINDER
                messages.append({"role": "tool", "content": result, "tool_name": call.name})
        messages.append({"role": "user", "content": "You have used all your tool calls. Write the final "
                                                    "answer now, using only the evidence above."})
        return self.llm.chat(messages, purpose="act").content

    # ------------------------------------------------------------------ main entry point

    def run(self, task: str) -> RunResult:
        self._started = time.time()
        self.toolbox.reset()
        usage_before = self.llm.usage.as_dict()
        trace: list[dict] = []
        tool_calls: list[dict] = []
        seen: set = set()

        plan = self._plan(task)
        self._emit(trace, "plan", steps=plan)
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(
                        plan="\n".join(f"{i}. {s}" for i, s in enumerate(plan, 1)))},
                    {"role": "user", "content": task}]

        drafts: list[dict] = []
        answer = ""
        for attempt in range(self.max_revisions + 1):
            answer = normalise_citations(self._act(messages, trace, tool_calls, seen))
            answer = self._ensure_citations(task, answer)
            self._emit(trace, "draft", attempt=attempt + 1, text=answer)
            if not self.reflect:
                drafts.append({"attempt": attempt + 1, "text": answer, "review": None})
                break
            review: Review = review_draft(self.llm, task, answer, self.toolbox.evidence, tool_calls,
                                          self.toolbox.saved_files, self.pass_score)
            drafts.append({"attempt": attempt + 1, "text": answer, "review": review.as_dict()})
            self._emit(trace, "reflection", attempt=attempt + 1, **review.as_dict())
            if review.passed or attempt == self.max_revisions:
                break
            messages.append({"role": "assistant", "content": answer})
            messages.append({"role": "user", "content": revision_message(review)})
            self._emit(trace, "revise", attempt=attempt + 2, feedback=review.problems)

        if self.reflect:  # a revision can be worse than the first draft: keep the best one
            answer = self._best(drafts)["text"]
        result = self._finish(task, answer, plan, drafts, tool_calls, trace, usage_before)
        self._emit(trace, "done", metrics=result.metrics, self_assessment=result.self_assessment)
        return result

    def _ensure_citations(self, task: str, draft: str) -> str:
        """If the model wrote no citations, force them with schema-constrained output (ids are an enum)."""
        items = self.toolbox.evidence.items
        if not items or re.search(r"\[S\d+\]", draft) or REFUSAL.search(draft):
            return draft
        schema = {"type": "object", "required": ["claims"], "properties": {"claims": {
            "type": "array", "minItems": 1, "maxItems": 10, "items": {
                "type": "object", "required": ["text", "source"], "properties": {
                    "text": {"type": "string"}, "source": {"type": "string", "enum": list(items)}}}}}}
        evidence = "\n\n".join(f"[{e.id}] {e.label}\n{e.text[:900]}" for e in items.values())
        out = self.llm.json([{"role": "user", "content": CITE_PROMPT.format(task=task, evidence=evidence, draft=draft)}],
                            schema, max_tokens=700, purpose="cite")
        lines = []
        for c in out.get("claims") or []:
            text = re.sub(r"\s*[\[(]S\d+[\])]", "", str(c.get("text", ""))).strip()
            if text and c.get("source") in items:
                lines.append(f"- {text} [{c['source']}]")
        return "\n".join(lines) or draft

    @staticmethod
    def _best(drafts: list[dict]) -> dict:
        return max(drafts, key=lambda d: (d["review"]["passed"], d["review"]["score"], d["attempt"]))

    def _finish(self, task, answer, plan, drafts, tool_calls, trace, usage_before) -> RunResult:
        cited = set(re.findall(r"\[(S\d+)\]", answer))
        evidence = [{"id": e.id, "label": e.label, "text": e.text}
                    for e in self.toolbox.evidence.items.values() if e.id in cited]
        usage = {k: (v - usage_before.get(k, 0) if isinstance(v, (int, float)) else v)
                 for k, v in self.llm.usage.as_dict().items()}
        scores = [d["review"]["score"] for d in drafts if d["review"]]
        metrics = {
            "seconds": round(time.time() - self._started, 1),
            "model": self.llm.model,
            "reflection": self.reflect,
            "attempts": len(drafts),
            "revised": len(drafts) > 1,
            "first_score": scores[0] if scores else None,
            "final_score": self._best(drafts)["review"]["score"] if scores else None,
            "passed_review": self._best(drafts)["review"]["passed"] if scores else None,
            "tool_calls": len(tool_calls),
            "tools_used": sorted({c["tool"] for c in tool_calls}),
            "tool_errors": sum(not c["ok"] for c in tool_calls),
            "evidence_gathered": len(self.toolbox.evidence.items),
            "evidence_cited": len(evidence),
            "files_saved": list(self.toolbox.saved_files),
            "llm_calls": usage["llm_calls"],
            "llm_seconds": usage["llm_seconds"],
        }
        assessment = self._self_assess(metrics, drafts)
        record = {"time": datetime.now().isoformat(timespec="seconds"), "task": task, **metrics,
                  "self_assessment": assessment}
        config.RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with config.RUNS_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return RunResult(task, answer, plan, drafts, tool_calls, evidence, list(self.toolbox.saved_files),
                         metrics, assessment, trace)

    @staticmethod
    def _self_assess(m: dict, drafts: list[dict]) -> str:
        """A short, factual account of how the run went (no extra LLM call)."""
        parts = [f"Used {m['tool_calls']} tool call(s) ({', '.join(m['tools_used']) or 'none'}) and "
                 f"{m['llm_calls']} LLM call(s) in {m['seconds']:.0f}s."]
        if m["reflection"] and m["first_score"] is not None:
            if m["revised"] and StudyAgent._best(drafts)["attempt"] == 1:
                parts.append(f"My first draft scored {m['first_score']}/5 in self-review and the revision was "
                             f"no better ({drafts[-1]['review']['score']}/5), so I kept the first draft.")
            elif m["revised"]:
                first_problems = drafts[0]["review"]["problems"]
                parts.append(f"My first draft scored {m['first_score']}/5 in self-review"
                             + (f" ({first_problems[0].rstrip('.')})" if first_problems else "")
                             + f"; after revising, it scored {m['final_score']}/5.")
            else:
                parts.append(f"My draft passed self-review first time ({m['final_score']}/5).")
            if not m["passed_review"]:
                parts.append("It still did not fully pass review, so treat the answer with care.")
        if m["tool_errors"]:
            parts.append(f"{m['tool_errors']} tool call(s) failed and were retried or skipped.")
        if m["files_saved"]:
            parts.append(f"Saved: {', '.join(m['files_saved'])}.")
        return " ".join(parts)
