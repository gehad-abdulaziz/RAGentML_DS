"""FastAPI Web Server for Student Performance Advisor.

Connects the Glassmorphism web UI with the project's shared auth, multi-session
history, long-term semantic memory (`src.memory`), and LangGraph service (`chat_turn`).
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agent.logger import log_event, setup_logger
from src.app.service import chat_turn
from src.memory import store
from src.memory.auth import AuthError, User, login, register
from src.memory.db import db, init_db

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = STATIC_DIR / "uploads"

app = FastAPI(title="Student Performance Advisor AI", version="2.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RegisterRequest(BaseModel):
    username: str
    password: str
    full_name: str


class LoginRequest(BaseModel):
    username: str
    password: str


class NewSessionRequest(BaseModel):
    user_id: int
    title: str = "New Chat"


class ChatRequest(BaseModel):
    user_id: int
    session_id: str | None = None
    message: str


class ProfileUpdateRequest(BaseModel):
    user_id: int
    profile: dict[str, Any]


class MemoryRequest(BaseModel):
    user_id: int
    text: str


def _get_user(user_id: int) -> User:
    with db() as conn:
        row = conn.execute(
            "SELECT id, username, display_name FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Student account not found.")
    return User(id=row["id"], username=row["username"], display_name=row["display_name"])


@app.on_event("startup")
def on_startup():
    init_db()
    setup_logger()


@app.get("/", response_class=HTMLResponse)
def index_page():
    return HTMLResponse((TEMPLATES_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/api/auth/register")
def register_endpoint(req: RegisterRequest):
    try:
        user = register(req.username, req.password, req.full_name)
        log_event("register", user_id=user.id)
        return {
            "status": "ok",
            "user": {
                "id": user.id,
                "username": user.username,
                "full_name": user.display_name,
                "profile": store.get_profile(user.id),
                "memories": store.list_memories(user.id),
            },
        }
    except AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/auth/login")
def login_endpoint(req: LoginRequest):
    try:
        user = login(req.username, req.password)
        log_event("login", user_id=user.id)
        return {
            "status": "ok",
            "user": {
                "id": user.id,
                "username": user.username,
                "full_name": user.display_name,
                "profile": store.get_profile(user.id),
                "memories": store.list_memories(user.id),
            },
        }
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc))


@app.get("/api/chat/sessions/{user_id}")
def list_sessions_endpoint(user_id: int):
    _get_user(user_id)
    sessions = store.list_sessions(user_id=user_id, limit=25)
    return {"status": "ok", "sessions": sessions}


@app.post("/api/chat/sessions/new")
def new_session_endpoint(req: NewSessionRequest):
    _get_user(req.user_id)
    sid = store.create_session(user_id=req.user_id, title=req.title)
    sessions = store.list_sessions(user_id=req.user_id, limit=25)
    created = next((s for s in sessions if s["id"] == sid), {"id": sid, "title": req.title})
    return {"status": "ok", "session": created}


@app.get("/api/chat/session/{session_id}/messages/{user_id}")
def session_messages_endpoint(session_id: str, user_id: int):
    _get_user(user_id)
    rows = store.get_history(user_id=user_id, session_id=session_id, limit=50)
    messages = [{"role": r, "content": c} for r, c in rows]
    return {"status": "ok", "messages": messages}


@app.get("/api/memories/{user_id}")
def list_memories_endpoint(user_id: int):
    _get_user(user_id)
    return {
        "status": "ok",
        "memories": store.list_memories(user_id),
        "profile": store.get_profile(user_id),
    }


@app.post("/api/memories/add")
def add_memory_endpoint(req: MemoryRequest):
    _get_user(req.user_id)
    ok, msg = store.add_memory(req.user_id, req.text, kind="note")
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"status": "ok", "message": msg, "memories": store.list_memories(req.user_id)}


@app.delete("/api/memories/{user_id}/{memory_id}")
def delete_memory_endpoint(user_id: int, memory_id: int):
    _get_user(user_id)
    deleted = store.delete_memory(user_id, memory_id)
    return {"status": "ok", "deleted": deleted, "memories": store.list_memories(user_id)}


@app.post("/api/profile/update")
def profile_update_endpoint(req: ProfileUpdateRequest):
    _get_user(req.user_id)
    mapping = {
        "hours_studied": "Hours_Studied",
        "attendance": "Attendance",
        "sleep_hours": "Sleep_Hours",
        "previous_scores": "Previous_Scores",
        "tutoring_sessions": "Tutoring_Sessions",
    }
    for k, v in req.profile.items():
        feat_name = mapping.get(k.lower(), k)
        if feat_name in mapping.values():
            store.set_profile(req.user_id, feat_name, v, source="user")
    return {"status": "ok", "profile": store.get_profile(req.user_id)}


@app.post("/api/agent/query")
def agent_query_endpoint(req: ChatRequest):
    """Run one turn through `chat_turn` with full history, identity, and long-term memory."""
    user = _get_user(req.user_id)
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Query message cannot be empty.")

    session_id = req.session_id
    if not session_id or not store.session_belongs_to(session_id, user.id):
        session_id = store.create_session(user_id=user.id, title="New chat")

    # Handle `/remember <fact>` shortcut seamlessly in Web UI too
    if user_msg.lower().startswith("/remember "):
        fact = user_msg[len("/remember "):].strip()
        ok, msg = store.add_memory(user.id, fact, kind="note")
        return {
            "status": "ok",
            "session_id": session_id,
            "reply": f"{'✅ Remembered' if ok else '⚠️ Not saved'}: {msg}" if ok else f"⚠️ {msg}",
            "tools_used": [],
            "iteration": 0,
            "memories": store.list_memories(user.id),
            "profile": store.get_profile(user.id),
        }

    try:
        result = chat_turn(user, session_id, user_msg)
        return {
            "status": "ok",
            "session_id": session_id,
            "reply": result.answer,
            "blocked": result.blocked,
            "tools_used": result.tools_used,
            "iteration": result.iterations,
            "guard_events": result.guard_events,
            "saved_profile": result.saved_profile,
            "saved_memories": result.saved_memories,
            "memories": store.list_memories(user.id),
            "profile": store.get_profile(user.id),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution error: {str(exc)}")


@app.post("/api/user/avatar")
async def upload_avatar(user_id: int = Form(...), file: UploadFile = File(...)):
    """Upload a profile picture. Saves as /static/uploads/<user_id>.<ext> and returns URL."""
    _get_user(user_id)
    ext = Path(file.filename or "avatar.png").suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image format.")
    dest = UPLOADS_DIR / f"{user_id}{ext}"
    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 5 MB).")
    dest.write_bytes(content)
    avatar_url = f"/static/uploads/{user_id}{ext}"
    with db() as conn:
        conn.execute(
            "UPDATE users SET avatar_url = ? WHERE id = ?", (avatar_url, user_id)
        )
    return {"status": "ok", "avatar_url": avatar_url}


@app.get("/api/user/avatar/{user_id}")
def get_avatar(user_id: int):
    """Return the stored avatar URL for a user (or null)."""
    with db() as conn:
        row = conn.execute(
            "SELECT avatar_url FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="User not found.")
    return {"status": "ok", "avatar_url": row["avatar_url"] if row else None}


@app.post("/api/agent/stream")
async def agent_stream_endpoint(req: ChatRequest):
    """SSE streaming endpoint — emits tokens as they arrive from the LLM."""
    user = _get_user(req.user_id)
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Query message cannot be empty.")

    session_id = req.session_id
    if not session_id or not store.session_belongs_to(session_id, user.id):
        session_id = store.create_session(user_id=user.id, title="New Chat")

    # /remember shortcut
    if user_msg.lower().startswith("/remember "):
        fact = user_msg[len("/remember "):].strip()
        ok, msg = store.add_memory(user.id, fact, kind="note")
        reply = f"{'✅ Remembered' if ok else '⚠️ Not saved'}: {msg}"

        async def _remember_gen():
            meta = {
                "type": "meta",
                "session_id": session_id,
                "tools_used": [],
                "iteration": 0,
                "memories": store.list_memories(user.id),
                "profile": store.get_profile(user.id),
            }
            yield f"data: {json.dumps({'type':'token','text': reply})}\n\n"
            yield f"data: {json.dumps(meta)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_remember_gen(), media_type="text/event-stream")

    async def _stream_gen():
        try:
            # Run agent synchronously (Qwen/Ollama via requests under the hood)
            # Emit a "thinking" ping so the cursor appears immediately
            yield f"data: {json.dumps({'type': 'thinking'})}\n\n"

            result = chat_turn(user, session_id, user_msg)

            # Stream the reply word-by-word so it feels live
            words = result.answer.split(" ")
            for i, word in enumerate(words):
                token = word + ("" if i == len(words) - 1 else " ")
                yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"

            # Send metadata frame at the end
            meta = {
                "type": "meta",
                "session_id": session_id,
                "blocked": result.blocked,
                "tools_used": result.tools_used,
                "iteration": result.iterations,
                "guard_events": result.guard_events,
                "saved_profile": result.saved_profile,
                "saved_memories": result.saved_memories,
                "memories": store.list_memories(user.id),
                "profile": store.get_profile(user.id),
            }
            yield f"data: {json.dumps(meta)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_stream_gen(), media_type="text/event-stream")


def main():
    import uvicorn
    uvicorn.run("src.web.app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
