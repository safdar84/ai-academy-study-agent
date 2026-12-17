"""Thin wrapper around the Ollama chat API: native tool calling, JSON-schema output, usage stats."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field

import ollama

from . import config


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall]
    seconds: float


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    by_purpose: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"llm_calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens, "llm_seconds": round(self.seconds, 1),
                "calls_by_purpose": dict(self.by_purpose)}


# Small models sometimes write a tool call as text instead of using the structured field.
_TEXT_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>|^\s*(\{\s*\"name\".*\})\s*$", re.S)


def parse_text_tool_calls(content: str, known_tools: set[str]) -> list[ToolCall]:
    calls = []
    for m in _TEXT_TOOL_CALL.finditer(content or ""):
        try:
            obj = json.loads(m.group(1) or m.group(2))
        except json.JSONDecodeError:
            continue
        name = obj.get("name") or obj.get("function", {}).get("name")
        args = obj.get("arguments") or obj.get("parameters") or obj.get("function", {}).get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if name in known_tools:
            calls.append(ToolCall(name, args))
    return calls


class LLM:
    def __init__(self, model: str = config.LLM_MODEL, temperature: float = config.LLM_TEMPERATURE):
        self.model = model
        self.temperature = temperature
        self.client = ollama.Client(host=config.OLLAMA_HOST)
        self.usage = Usage()

    def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None,
             max_tokens: int = 700, purpose: str = "chat") -> LLMReply:
        started = time.time()
        resp = self.client.chat(
            model=self.model, messages=messages, tools=tools or None, format=schema, stream=False,
            keep_alive="30m",
            options={"temperature": self.temperature, "num_ctx": config.LLM_CONTEXT_TOKENS,
                     "num_predict": max_tokens},
        )
        seconds = time.time() - started
        msg = resp.message
        calls = [ToolCall(tc.function.name, dict(tc.function.arguments or {})) for tc in (msg.tool_calls or [])]
        content = msg.content or ""
        if not calls and tools:
            calls = parse_text_tool_calls(content, {t["function"]["name"] for t in tools})
            if calls:
                content = ""
        u = self.usage
        u.calls += 1
        u.prompt_tokens += resp.prompt_eval_count or 0
        u.output_tokens += resp.eval_count or 0
        u.seconds += seconds
        u.by_purpose[purpose] = u.by_purpose.get(purpose, 0) + 1
        if os.environ.get("AGENT_DEBUG"):
            print(f"   [llm] {purpose:<8} prompt={resp.prompt_eval_count or 0:>5} tok  out={resp.eval_count or 0:>4} tok"
                  f"  {seconds:5.1f}s", file=sys.stderr, flush=True)
        return LLMReply(content.strip(), calls, seconds)

    def json(self, messages: list[dict], schema: dict, max_tokens: int = 500, purpose: str = "json") -> dict:
        """Structured output constrained by a JSON schema (reliable even for small models)."""
        reply = self.chat(messages, schema=schema, max_tokens=max_tokens, purpose=purpose)
        try:
            return json.loads(reply.content)
        except json.JSONDecodeError:
            return {}
