"""Self-reflection: the agent reviews its own draft before answering.

Two layers, so the review is not just "the model grading itself":
1. Deterministic checks (cheap, reliable): citations must point to evidence that exists, numbers in
   the answer must appear in the evidence, a requested file must actually have been saved, and the
   course material must have been consulted at all.
2. An LLM critique with a JSON schema: is every claim supported, is every part of the task done,
   and if not, what should be searched to fix it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM
from .tools import EvidenceRegistry

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "complete": {"type": "boolean"},
        "problems": {"type": "array", "items": {"type": "string"}},
        "search_query": {"type": "string"},
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["supported", "complete", "problems", "search_query", "score"],
}

REVIEW_PROMPT = """You are a strict reviewer checking a study assistant's draft answer before the student sees it.

TASK FROM THE STUDENT:
{task}

EVIDENCE THE ASSISTANT RETRIEVED:
{evidence}

DRAFT ANSWER:
{draft}

Check:
1. Supported: is every factual claim (especially numbers, names, products) stated in the evidence? A number \
attached to the wrong product counts as unsupported.
2. Complete: does the draft do everything the task asks (every sub-question, requested format or length)?
3. Citations: are claims cited with evidence ids like [S1]?

Score 1-5: 5 = fully supported and complete; 4 = minor issues only; 3 = one real problem; 1-2 = wrong or \
mostly unsupported. List each concrete problem in one short sentence. If information is missing, give a \
short search_query that would find it, otherwise an empty string."""

NUMBER = re.compile(r"(?<![\w\[.])(\d{2,}(?:[.,]\d+)*%?|\d+(?:\.\d+)%?)(?![\w\]])")
REFUSAL = re.compile(r"(could not|couldn't|cannot|can't|unable to) find|not (covered|mentioned|discussed) in", re.I)
SAVE_REQUEST = re.compile(r"\b(save|saved|store|file|download)\b", re.I)


@dataclass
class Review:
    score: int
    passed: bool
    problems: list[str] = field(default_factory=list)
    search_query: str = ""
    checks: dict = field(default_factory=dict)  # deterministic check results, for the trace and evaluation

    def as_dict(self) -> dict:
        return {"score": self.score, "passed": self.passed, "problems": self.problems,
                "search_query": self.search_query, "checks": self.checks}


def _numbers(text: str) -> set[str]:
    out = set()
    for line in text.splitlines():
        line = re.sub(r"^\s*\d+[.)]\s+", "", line)  # numbered-list markers are not claims
        line = re.sub(r"\[S\d+\]", "", line)        # neither are citation ids
        out |= {m.replace(",", "") for m in NUMBER.findall(line)}
    return out


def deterministic_checks(task: str, draft: str, evidence: EvidenceRegistry, tool_calls: list[dict],
                         saved_files: list[str]) -> tuple[list[str], dict]:
    problems, checks = [], {}
    cited = set(re.findall(r"\[(S\d+)\]", draft))
    invalid = sorted(cited - set(evidence.items))
    checks["citations"] = sorted(cited)
    checks["invalid_citations"] = invalid
    if invalid:
        problems.append(f"Cites evidence that does not exist: {', '.join(invalid)}.")
    refusal = bool(REFUSAL.search(draft))
    if evidence.items and not cited and not refusal:
        problems.append("Claims are not cited; add evidence ids like [S1] after each claim.")

    evidence_text = " ".join(e.text for e in evidence.items.values()).replace(",", "")
    unsupported = sorted(n for n in _numbers(draft) if n.rstrip("%") not in evidence_text)
    checks["unsupported_numbers"] = unsupported
    if unsupported:
        problems.append(f"These numbers do not appear in the evidence: {', '.join(unsupported)}. "
                        "Remove them or find a source.")

    if not tool_calls:
        problems.append("The answer was written without consulting the course material; search it first.")
    wants_file = bool(SAVE_REQUEST.search(task))
    checks["file_requested"], checks["file_saved"] = wants_file, bool(saved_files)
    if wants_file and not saved_files:
        problems.append("The student asked for a saved file, but save_study_file was not called.")
    return problems, checks


def review_draft(llm: LLM, task: str, draft: str, evidence: EvidenceRegistry, tool_calls: list[dict],
                 saved_files: list[str], pass_score: int) -> Review:
    problems, checks = deterministic_checks(task, draft, evidence, tool_calls, saved_files)
    evidence_text = "\n\n".join(f"[{e.id}] {e.label}\n{e.text[:1500]}" for e in evidence.items.values()) \
        or "(none)"
    verdict = llm.json(
        [{"role": "user", "content": REVIEW_PROMPT.format(task=task, evidence=evidence_text, draft=draft)}],
        REVIEW_SCHEMA, max_tokens=350, purpose="reflect")
    score = int(verdict.get("score") or 3)
    llm_problems = [p for p in verdict.get("problems") or [] if isinstance(p, str) and p.strip()]
    if verdict.get("supported") is False or verdict.get("complete") is False:
        score = min(score, 3)
    if problems:  # hard evidence of a problem caps the score whatever the model thinks
        score = min(score, 3)
    all_problems = problems + [p for p in llm_problems if p not in problems]
    passed = score >= pass_score and not problems
    return Review(score, passed, all_problems if not passed else llm_problems,
                  (verdict.get("search_query") or "").strip(), checks)


def revision_message(review: Review) -> str:
    lines = "\n".join(f"- {p}" for p in review.problems) or "- The answer can be more complete and precise."
    search = (f"First call search_course with the query \"{review.search_query}\" to find the missing "
              "information. " if review.search_query else "")
    return (f"Self-review of your draft found these problems:\n{lines}\n\n"
            f"Revise it. {search}Remove or correct anything not supported by the evidence, cite [S#] ids, "
            "and complete every part of the task. Then write the full improved answer.")
