"""Sessions, chat history, student profile and long-term memory.

Three kinds of memory:
  1. Chat history  - messages of a session (short-term, trimmed to HISTORY_MESSAGES).
  2. Profile       - the student's saved ML features (Hours_Studied, Attendance ...). Saved
                     automatically, but only values the student actually wrote.
  3. Memories      - short free-text facts ("weak in Calculus", "exam on 12 Dec"). Added with
                     /remember, optionally by the LLM extractor. Recalled by semantic search.

Every function takes user_id and only touches that user's rows.
"""
from __future__ import annotations

import json
import math
import re
import time
import uuid
from typing import Any

from src import config
from src.agent.middleware import clean_text, is_safe_memory_text
from src.memory.db import db
from src.tools.features import ALL_FEATURES, CATEGORIES, NUMERIC_RANGES

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


# ------------------------------------------------------------------- sessions

def create_session(user_id: int, title: str | None = None) -> str:
    sid = uuid.uuid4().hex
    now = time.time()
    with db() as conn:
        conn.execute(
            "INSERT INTO sessions (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
            (sid, user_id, (title or "New chat")[:80], now, now),
        )
    return sid


def list_sessions(user_id: int, limit: int = 10) -> list[dict]:
    with db() as conn:
        rows = conn.execute(
            "SELECT s.id, s.title, s.created_at, s.updated_at, "
            "(SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS n_messages "
            "FROM sessions s WHERE s.user_id = ? ORDER BY s.updated_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def session_belongs_to(session_id: str, user_id: int) -> bool:
    with db() as conn:
        return conn.execute(
            "SELECT 1 FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
        ).fetchone() is not None


def add_message(user_id: int, session_id: str, role: str, content: str) -> None:
    if not session_belongs_to(session_id, user_id):
        raise PermissionError("Session does not belong to this user.")
    now = time.time()
    with db() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, ts) VALUES (?,?,?,?)",
            (session_id, role, content, now),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        if role == "user":
            conn.execute(
                "UPDATE sessions SET title = ? WHERE id = ? AND title = 'New chat'",
                (re.sub(r"\s+", " ", content).strip()[:50] or "New chat", session_id),
            )


def get_history(user_id: int, session_id: str, limit: int | None = None) -> list[tuple[str, str]]:
    """Last `limit` messages of the session as [(role, content), ...] oldest first."""
    limit = limit or config.HISTORY_MESSAGES
    if not session_belongs_to(session_id, user_id):
        return []
    with db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [(r["role"], r["content"]) for r in reversed(rows)]


# -------------------------------------------------------------------- profile

def set_profile(user_id: int, key: str, value: Any, source: str = "user") -> None:
    with db() as conn:
        conn.execute(
            "INSERT INTO profile (user_id, key, value_json, source, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(user_id, key) DO UPDATE SET value_json = excluded.value_json, "
            "source = excluded.source, updated_at = excluded.updated_at",
            (user_id, key, json.dumps(value, ensure_ascii=False), source, time.time()),
        )


def get_profile(user_id: int) -> dict[str, Any]:
    with db() as conn:
        rows = conn.execute("SELECT key, value_json FROM profile WHERE user_id = ?", (user_id,)).fetchall()
    return {r["key"]: json.loads(r["value_json"]) for r in rows}


def delete_profile_key(user_id: int, key: str) -> bool:
    with db() as conn:
        return conn.execute(
            "DELETE FROM profile WHERE user_id = ? AND key = ?", (user_id, key)
        ).rowcount > 0


def clear_profile(user_id: int) -> int:
    with db() as conn:
        return conn.execute("DELETE FROM profile WHERE user_id = ?", (user_id,)).rowcount


# ------------------------------------------------------------------- memories

_embed_state = {"failed_at": 0.0}


def _embed(text: str) -> list[float] | None:
    """Embed with the same multilingual model as the RAG tool. None if unavailable."""
    if time.time() - _embed_state["failed_at"] < 300:
        return None
    try:
        from src.tools import vector_tool

        return vector_tool._embed_query(text)
    except Exception:  # noqa: BLE001 - model not downloaded / offline -> keyword fallback
        _embed_state["failed_at"] = time.time()
        return None


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"\w+", text.lower()) if len(t) > 2}


def add_memory(user_id: int, text: str, kind: str = "note") -> tuple[bool, str]:
    """Save one long-term memory. Returns (saved, message)."""
    text = re.sub(r"\s+", " ", clean_text(text))
    ok, why = is_safe_memory_text(text)
    if not ok:
        return False, f"Not saved: {why}."
    vector = _embed(text)
    with db() as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO memories (user_id, text, kind, embedding, created_at) "
            "VALUES (?,?,?,?,?)",
            (user_id, text, kind, json.dumps(vector) if vector else None, time.time()),
        )
        if cur.rowcount == 0:
            return False, "Already remembered."
        # keep the table small: drop the oldest beyond the cap
        conn.execute(
            "DELETE FROM memories WHERE user_id = ? AND id NOT IN ("
            "SELECT id FROM memories WHERE user_id = ? ORDER BY id DESC LIMIT ?)",
            (user_id, user_id, config.MEMORY_MAX_PER_USER),
        )
    return True, "Saved."


def list_memories(user_id: int) -> list[dict]:
    with db() as conn:
        rows = conn.execute(
            "SELECT id, text, kind, created_at FROM memories WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_memory(user_id: int, memory_id: int) -> bool:
    with db() as conn:
        return conn.execute(
            "DELETE FROM memories WHERE user_id = ? AND id = ?", (user_id, memory_id)
        ).rowcount > 0


def clear_memories(user_id: int) -> int:
    with db() as conn:
        return conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,)).rowcount


def search_memories(user_id: int, query: str, k: int | None = None) -> list[dict]:
    """Most relevant memories for the query (semantic; keyword overlap as a fallback)."""
    k = k or config.MEMORY_TOP_K
    with db() as conn:
        rows = conn.execute(
            "SELECT id, text, kind, embedding FROM memories WHERE user_id = ?", (user_id,)
        ).fetchall()
    if not rows:
        return []

    scored: list[tuple[float, dict]] = []
    qvec = _embed(query) if any(r["embedding"] for r in rows) else None
    q_tokens = _tokens(query)
    for r in rows:
        item = {"id": r["id"], "text": r["text"], "kind": r["kind"]}
        if qvec and r["embedding"]:
            vec = json.loads(r["embedding"])
            dot = sum(a * b for a, b in zip(qvec, vec))
            norm = math.sqrt(sum(a * a for a in qvec)) * math.sqrt(sum(b * b for b in vec)) or 1.0
            score = dot / norm
            if score >= config.MEMORY_MIN_SCORE:
                scored.append((score, item))
        else:
            t = _tokens(r["text"])
            overlap = len(q_tokens & t) / (len(t) or 1)
            if overlap > 0:
                scored.append((overlap, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:k]]


# ------------------------------------------------------------ prompt integration

def build_memory_context(user_id: int, user_name: str, query: str) -> tuple[str, dict[str, Any]]:
    """Return (text for the system prompt, profile features dict for the ML tool)."""
    from src.agent.prompts import MEMORY_BLOCK_TEMPLATE

    profile = {k: v for k, v in get_profile(user_id).items() if k in ALL_FEATURES}
    memories = search_memories(user_id, query)
    if not profile and not memories:
        return "", profile

    profile_text = (
        "Saved profile values: " + ", ".join(f"{k}={v}" for k, v in profile.items())
        if profile else "Saved profile values: none"
    )
    memory_text = (
        "Relevant memories:\n" + "\n".join(f"- {m['text']}" for m in memories)
        if memories else "Relevant memories: none"
    )
    return MEMORY_BLOCK_TEMPLATE.format(
        name=user_name, profile=profile_text, memories=memory_text
    ), profile


def _grounded(name: str, value: Any, user_text: str) -> bool:
    """Only save a value the student really wrote (protects against LLM-invented values)."""
    text = user_text.translate(_ARABIC_DIGITS)
    if name in NUMERIC_RANGES:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        return any(abs(float(n) - number) < 1e-9 for n in re.findall(r"\d+(?:\.\d+)?", text))
    if name in CATEGORIES:
        return isinstance(value, str) and value.lower() in text.lower()
    return False


def remember_from_turn(user_id: int, user_text: str, tool_results: list[dict]) -> dict[str, list]:
    """Deterministic auto-memory after a turn. Returns what was saved (for logging)."""
    saved: dict[str, list] = {"profile": [], "memories": []}
    for r in tool_results:
        out = r.get("output") or {}
        if out.get("status") != "ok":
            continue
        args = r.get("input") or {}
        if r.get("tool") == "predict_performance":
            feats = args.get("features") if isinstance(args.get("features"), dict) else args
            for name, value in feats.items():
                if name in ALL_FEATURES and _grounded(name, value, user_text):
                    set_profile(user_id, name, value, source="user")
                    saved["profile"].append(name)
        elif r.get("tool") == "query_graph" and out.get("data", {}).get("rows"):
            params = args.get("params") or {}
            for key in ("course", "topic", "subject"):
                if isinstance(params.get(key), str):
                    ok, _ = add_memory(user_id, f"Asked about the {key}: {params[key].strip()}", "interest")
                    if ok:
                        saved["memories"].append(params[key])
    return saved
