"""Evaluate the agent on eval/tasks.json.

    uv run python evaluate.py                       # full run, with self-reflection
    uv run python evaluate.py --no-reflection       # ablation: same tasks without self-review
    uv run python evaluate.py --only notes-chunking quiz-graphrag
    uv run python evaluate.py --compare eval/results/no_reflection.json eval/results/reflection.json

Per task it measures:
  accuracy     key-fact recall: share of expected facts present in the answer (and saved file)
  tool choice  were the expected tools used (and enough separate searches for multi-part tasks)?
  action       for "save it" tasks: was a file actually written?
  refusal      for out-of-scope tasks: did the agent say it is not covered instead of inventing?
  citations    do all [S#] citations point to evidence the agent really retrieved?
  relevance, groundedness, clarity   1-5 scores from a separate, stronger judge model (qwen2.5:7b)
A task succeeds when tool choice, action, citations and (accuracy >= 50% or a correct refusal) all hold.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from study_agent import config
from study_agent.agent import StudyAgent
from study_agent.llm import LLM
from study_agent.reflection import REFUSAL
from study_agent.tools import Toolbox

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"relevance": {"type": "integer", "minimum": 1, "maximum": 5},
                   "groundedness": {"type": "integer", "minimum": 1, "maximum": 5},
                   "clarity": {"type": "integer", "minimum": 1, "maximum": 5},
                   "comment": {"type": "string"}},
    "required": ["relevance", "groundedness", "clarity", "comment"],
}
JUDGE_PROMPT = """You are grading an AI study assistant. Be strict and fair.

TASK: {task}

EVIDENCE THE ASSISTANT CITED:
{evidence}

ANSWER:
{answer}

Score 1-5 each:
- relevance: does it address exactly what the task asks, all parts?
- groundedness: is every claim supported by the cited evidence? (5 = all supported, 1 = mostly invented)
- clarity: is it well organised, concise and easy to study from?
Give a one-sentence comment."""


def recall(text: str, facts: list[str]) -> float | None:
    if not facts:
        return None
    t = text.lower()
    return sum(f.lower() in t for f in facts) / len(facts)


def grade(case: dict, r, judge: LLM | None, notes_dir: Path) -> dict:
    used = [c["tool"] for c in r.tool_calls]
    searches = used.count("search_course")
    tool_ok = all(t in used for t in case["expected_tools"]) and searches >= case.get("min_searches", 0)
    file_text = ""
    for name in r.saved_files:
        p = notes_dir / name
        if p.exists():
            file_text += "\n" + p.read_text(encoding="utf-8")
    file_ok = bool(r.saved_files) if case.get("expect_file") else True
    accuracy = recall(r.answer + file_text, case["key_facts"])
    refusal_ok = bool(REFUSAL.search(r.answer)) if case.get("expect_refusal") else None
    cited = set(re.findall(r"\[(S\d+)\]", r.answer + file_text))
    gathered = {f"S{i}" for i in range(1, r.metrics["evidence_gathered"] + 1)}
    citations_ok = cited <= gathered

    scores = {}
    if judge:
        evidence = "\n\n".join(f"[{e['id']}] {e['label']}\n{e['text'][:1200]}" for e in r.evidence) or "(none)"
        answer = r.answer + (f"\n\n[Saved file content]\n{file_text[:2500]}" if file_text else "")
        scores = judge.json([{"role": "user", "content": JUDGE_PROMPT.format(
            task=case["task"], evidence=evidence, answer=answer)}], JUDGE_SCHEMA, max_tokens=200, purpose="judge")

    content_ok = (refusal_ok if case.get("expect_refusal") else (accuracy or 0) >= 0.5)
    return {
        "id": case["id"], "category": case["category"],
        "success": bool(tool_ok and file_ok and citations_ok and content_ok),
        "accuracy": accuracy, "tool_ok": tool_ok, "file_ok": file_ok, "refusal_ok": refusal_ok,
        "citations_ok": citations_ok, "searches": searches, "tools_used": sorted(set(used)),
        "relevance": scores.get("relevance"), "groundedness": scores.get("groundedness"),
        "clarity": scores.get("clarity"), "judge_comment": scores.get("comment"),
        **{k: r.metrics[k] for k in ("seconds", "llm_calls", "tool_calls", "attempts", "revised",
                                      "first_score", "final_score")},
        "answer": r.answer, "self_assessment": r.self_assessment,
    }


def mean(values) -> float | None:
    v = [x for x in values if x is not None]
    return round(sum(v) / len(v), 2) if v else None


def summarise(rows: list[dict]) -> dict:
    revised = [r for r in rows if r["revised"]]
    return {
        "tasks": len(rows),
        "success_rate": mean([float(r["success"]) for r in rows]),
        "accuracy_key_facts": mean([r["accuracy"] for r in rows]),
        "tool_choice_accuracy": mean([float(r["tool_ok"]) for r in rows]),
        "relevance": mean([r["relevance"] for r in rows]),
        "groundedness": mean([r["groundedness"] for r in rows]),
        "clarity": mean([r["clarity"] for r in rows]),
        "revision_rate": round(len(revised) / len(rows), 2),
        "self_review_gain_when_revised": mean([r["final_score"] - r["first_score"] for r in revised
                                               if r["first_score"] is not None]),
        "avg_seconds": mean([r["seconds"] for r in rows]),
        "avg_llm_calls": mean([r["llm_calls"] for r in rows]),
    }


def write_markdown(path: Path, title: str, summary: dict, rows: list[dict]) -> None:
    lines = [f"# {title}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "| Task | Success | Accuracy | Tools | Rel/Grnd/Clar | Revised | Self-review | Time |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        acc = "refusal ok" if r["refusal_ok"] else (f"{r['accuracy']:.0%}" if r["accuracy"] is not None else "–")
        review = f"{r['first_score']}→{r['final_score']}" if r["revised"] else f"{r['final_score']}"
        lines.append(f"| {r['id']} | {'✅' if r['success'] else '❌'} | {acc} | {'ok' if r['tool_ok'] else 'missing'} "
                     f"| {r['relevance']}/{r['groundedness']}/{r['clarity']} | {'yes' if r['revised'] else 'no'} "
                     f"| {review} | {r['seconds']:.0f}s |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(a_path: str, b_path: str) -> None:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    print(f"| Metric | {a['name']} | {b['name']} |\n|---|---|---|")
    for k in a["summary"]:
        print(f"| {k} | {a['summary'][k]} | {b['summary'][k]} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-reflection", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--only", nargs="*", help="task ids to run")
    ap.add_argument("--name", help="results file name (default: reflection / no_reflection)")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.compare:
        return compare(*args.compare)

    cases = json.loads(Path("eval/tasks.json").read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    name = args.name or ("no_reflection" if args.no_reflection else "reflection")
    toolbox = Toolbox(notes_dir=config.OUTPUTS_DIR / "eval_notes" / name)
    agent = StudyAgent(toolbox=toolbox, reflect=not args.no_reflection)
    judge = None if args.no_judge else LLM(config.JUDGE_MODEL, temperature=0)
    print(f"Evaluating {len(cases)} tasks · agent {agent.llm.model} · reflection {agent.reflect} · "
          f"judge {judge.model if judge else 'off'}")

    rows, started = [], time.time()
    for i, case in enumerate(cases, 1):
        r = agent.run(case["task"])
        row = grade(case, r, judge, toolbox.notes_dir)
        rows.append(row)
        print(f"[{i}/{len(cases)}] {case['id']:<22} {'PASS' if row['success'] else 'FAIL'}  "
              f"acc={row['accuracy']}  tools={row['tools_used']}  review={row['first_score']}→{row['final_score']}"
              f"  judge={row['relevance']}/{row['groundedness']}/{row['clarity']}  {row['seconds']:.0f}s", flush=True)

    summary = summarise(rows)
    out = Path("eval/results")
    out.mkdir(parents=True, exist_ok=True)
    payload = {"name": name, "model": agent.llm.model, "judge": judge.model if judge else None,
               "minutes": round((time.time() - started) / 60, 1), "summary": summary, "tasks": rows}
    (out / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    write_markdown(out / f"{name}.md", f"Evaluation: {name}", summary, rows)
    print("\n" + json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
