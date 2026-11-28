"""Optional LLM-based memory extraction (MEMORY_LLM_EXTRACT=1 in .env).

After a turn, ask the model for up to 3 durable facts about the student. Everything it
returns goes through the same safety screen as /remember. Failures are ignored: memory
is a bonus and must never break a chat turn.
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.middleware import clean_model_output

_PROMPT = (
    "Extract up to 3 DURABLE facts about the student from the message below: goals, weak or "
    "strong subjects, courses they take, exam dates, study preferences. Ignore questions, "
    "small talk, and anything about the assistant. Return ONLY a JSON array of short strings "
    "(each under 120 characters, in the student's language), or [] if there is nothing."
)


def extract_memories(user_text: str) -> list[str]:
    try:
        from src.agent.llm import get_llm

        llm = get_llm(bind_tools=False)
        reply = llm.invoke([SystemMessage(content=_PROMPT), HumanMessage(content=user_text)])
        raw = clean_model_output(getattr(reply, "content", ""))
        match = re.search(r"\[.*\]", raw, re.S)
        items = json.loads(match.group(0)) if match else []
        return [s.strip() for s in items if isinstance(s, str)][:3]
    except Exception:  # noqa: BLE001
        return []
