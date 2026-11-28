"""A scripted stand-in for the chat model (no Ollama needed in tests)."""
from __future__ import annotations

from langchain_core.messages import AIMessage


def tool_call(name: str, args: dict, call_id: str = "c1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def ai_calls(*calls: dict, content: str = "") -> AIMessage:
    """An AI reply that asks for one or more tool calls."""
    return AIMessage(content=content, tool_calls=list(calls))


class ScriptedLLM:
    """Returns the scripted replies in order. Items may be AIMessage, str or Exception."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[list] = []

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        item = self.script.pop(0) if self.script else AIMessage(content="(script finished)")
        if callable(item):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return AIMessage(content=item)
        return item
