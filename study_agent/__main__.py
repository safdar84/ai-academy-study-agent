"""Command-line agent.

    uv run python -m study_agent "Compare ChromaDB and Qdrant and save notes on it"
    uv run python -m study_agent --no-reflection "What is GraphRAG?"
    uv run python -m study_agent                    # interactive
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from . import config
from .agent import StudyAgent
from .llm import LLM

ICONS = {"plan": "🧭", "tool_call": "🔧", "tool_result": "📄", "draft": "✍️", "reflection": "🪞",
         "revise": "🔁", "done": "✅"}


def print_event(kind: str, e: dict) -> None:
    icon = ICONS.get(kind, "•")
    if kind == "plan":
        print(f"\n{icon} Plan:")
        for i, s in enumerate(e["steps"], 1):
            print(f"   {i}. {s}")
    elif kind == "tool_call":
        args = ", ".join(f"{k}={v!r}" for k, v in e["arguments"].items())
        print(f"{icon} [{e['t']:>5.0f}s] {e['tool']}({textwrap.shorten(args, 100)})")
    elif kind == "tool_result":
        print(f"   {icon} {textwrap.shorten(e['result'].replace(chr(10), ' '), 140)}")
    elif kind == "draft":
        print(f"{icon} [{e['t']:>5.0f}s] Draft {e['attempt']} written ({len(e['text'].split())} words)")
    elif kind == "reflection":
        verdict = "PASS" if e["passed"] else "REVISE"
        print(f"{icon} Self-review of draft {e['attempt']}: {e['score']}/5 → {verdict}")
        for p in e["problems"]:
            print(f"   - {p}")
    elif kind == "revise":
        print(f"{icon} Revising (attempt {e['attempt']})…")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="*")
    ap.add_argument("--no-reflection", action="store_true", help="skip self-review (for comparison)")
    ap.add_argument("--model", default=config.LLM_MODEL)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # show each step as it happens

    agent = StudyAgent(llm=LLM(args.model), reflect=not args.no_reflection, on_event=print_event)
    tasks = [" ".join(args.task)] if args.task else None
    while True:
        task = tasks.pop() if tasks else input("\nTask (empty to quit): ").strip()
        if not task:
            return
        r = agent.run(task)
        print("\n" + "=" * 70 + f"\n{r.answer}\n" + "=" * 70)
        for ev in r.evidence:
            print(f"[{ev['id']}] {ev['label']}")
        print(f"\n🪞 {r.self_assessment}")
        if args.task:
            return


if __name__ == "__main__":
    main()
