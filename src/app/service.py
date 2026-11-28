"""One chat turn with identity, history and long-term memory.

The CLI (and any future web UI / API) calls `chat_turn()`; all the glue lives here:

  load history -> build memory context -> run the agent graph ->
  save messages -> update profile / memories -> return the answer
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src import config
from src.agent.graph import run_agent
from src.agent.logger import log_event
from src.agent.middleware import redact_sensitive
from src.memory import store
from src.memory.auth import User
from src.memory.extract import extract_memories


@dataclass
class TurnResult:
    answer: str
    blocked: bool = False
    iterations: int = 0
    tools_used: list[str] = field(default_factory=list)
    guard_events: list[str] = field(default_factory=list)
    saved_profile: list[str] = field(default_factory=list)
    saved_memories: list[str] = field(default_factory=list)


def _to_messages(history: list[tuple[str, str]]) -> list[BaseMessage]:
    return [HumanMessage(content=c) if role == "user" else AIMessage(content=c)
            for role, c in history]


def _answer_text(state: dict[str, Any]) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def chat_turn(user: User, session_id: str, text: str) -> TurnResult:
    history = _to_messages(store.get_history(user.id, session_id, config.HISTORY_MESSAGES))
    memory_context, profile = store.build_memory_context(user.id, user.display_name, text)

    state = run_agent(
        text, history=history, user_id=user.id, session_id=session_id,
        user_name=user.display_name, memory_context=memory_context, profile_features=profile,
    )
    answer = _answer_text(state)
    result = TurnResult(
        answer=answer,
        blocked=bool(state.get("blocked")),
        iterations=state.get("iteration", 0),
        tools_used=[r["tool"] for r in state.get("tool_results", [])],
        guard_events=list(state.get("guard_events", [])),
    )
    if result.blocked:  # rejected input is never stored in history or memory
        return result

    # redact before storing: history is replayed to the LLM in later turns
    store.add_message(user.id, session_id, "user", redact_sensitive(text))
    store.add_message(user.id, session_id, "assistant", answer)

    saved = store.remember_from_turn(user.id, text, state.get("tool_results", []))
    result.saved_profile, result.saved_memories = saved["profile"], saved["memories"]

    if config.MEMORY_LLM_EXTRACT:
        for fact in extract_memories(text):
            ok, _ = store.add_memory(user.id, fact, "fact")
            if ok:
                result.saved_memories.append(fact)

    if result.saved_profile or result.saved_memories:
        log_event("memory_saved", user_id=user.id, session_id=session_id,
                  profile=result.saved_profile, memories=len(result.saved_memories))
    return result
