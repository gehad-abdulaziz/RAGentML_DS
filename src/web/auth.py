"""Authentication, student profile, and multi-session chat history with SQLite.

Provides secure password hashing (PBKDF2/SHA256), persistent student profiles,
and multi-session chat history so the Academic Advisor knows who it is talking to
and remembers previous turns and sessions.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from typing import Any

from src import config

DB_PATH = config.PROJECT_ROOT / "data" / "advisor_users.sqlite"


def get_db() -> sqlite3.Connection:
    """Connect to SQLite database with foreign keys and dict-like row access."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize user, profile, chat_sessions, and chat_history tables."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                department TEXT DEFAULT 'Computer Science',
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_profiles (
                user_id INTEGER PRIMARY KEY,
                hours_studied REAL DEFAULT 15.0,
                attendance REAL DEFAULT 85.0,
                sleep_hours REAL DEFAULT 7.0,
                previous_scores REAL DEFAULT 78.0,
                tutoring_sessions INTEGER DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT DEFAULT 'New Chat',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_id INTEGER,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tools_used TEXT DEFAULT '[]',
                iteration_count INTEGER DEFAULT 0,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            )
        """)
        # Safe migration if chat_history existed without session_id
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(chat_history)").fetchall()]
        if "session_id" not in cols:
            conn.execute("ALTER TABLE chat_history ADD COLUMN session_id INTEGER")
        conn.commit()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations=100000,
    ).hex()


def register_user(username: str, password: str, full_name: str, department: str = "Computer Science") -> dict[str, Any]:
    init_db()
    username = username.strip().lower()
    full_name = full_name.strip()
    if not username or not password or not full_name:
        return {"status": "error", "error": "All fields are required."}

    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)

    try:
        with get_db() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, full_name, department, password_hash, salt) VALUES (?, ?, ?, ?, ?)",
                (username, full_name, department, pw_hash, salt),
            )
            user_id = cur.lastrowid
            conn.execute("INSERT INTO student_profiles (user_id) VALUES (?)", (user_id,))
            conn.commit()
            return {
                "status": "ok",
                "user": {
                    "id": user_id,
                    "username": username,
                    "full_name": full_name,
                    "department": department,
                },
            }
    except sqlite3.IntegrityError:
        return {"status": "error", "error": "Username already exists. Please pick another."}
    except Exception as exc:
        return {"status": "error", "error": f"Registration failed: {str(exc)}"}


def authenticate_user(username: str, password: str) -> dict[str, Any]:
    init_db()
    username = username.strip().lower()
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if not row:
            return {"status": "error", "error": "Invalid username or password."}

        pw_hash = _hash_password(password, row["salt"])
        if not secrets.compare_digest(pw_hash, row["password_hash"]):
            return {"status": "error", "error": "Invalid username or password."}

        prof = conn.execute("SELECT * FROM student_profiles WHERE user_id = ?", (row["id"],)).fetchone()
        return {
            "status": "ok",
            "user": {
                "id": row["id"],
                "username": row["username"],
                "full_name": row["full_name"],
                "department": row["department"],
                "profile": dict(prof) if prof else {},
            },
        }


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    init_db()
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, username, full_name, department FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not row:
            return None
        prof = conn.execute("SELECT * FROM student_profiles WHERE user_id = ?", (user_id,)).fetchone()
        user = dict(row)
        user["profile"] = dict(prof) if prof else {}
        return user


def update_student_profile(user_id: int, updates: dict[str, Any]) -> dict[str, Any]:
    allowed = ["hours_studied", "attendance", "sleep_hours", "previous_scores", "tutoring_sessions"]
    fields, values = [], []
    for k, v in updates.items():
        k_clean = k.lower()
        if k_clean in allowed:
            fields.append(f"{k_clean} = ?")
            values.append(float(v))

    if not fields:
        return {"status": "ok", "message": "No valid fields to update."}

    values.append(user_id)
    with get_db() as conn:
        conn.execute(f"UPDATE student_profiles SET {', '.join(fields)} WHERE user_id = ?", values)
        conn.commit()
        prof = conn.execute("SELECT * FROM student_profiles WHERE user_id = ?", (user_id,)).fetchone()
        return {"status": "ok", "profile": dict(prof)}


def create_chat_session(user_id: int, title: str = "New Chat") -> dict[str, Any]:
    init_db()
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO chat_sessions (user_id, title) VALUES (?, ?)",
            (user_id, title[:60]),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)


def get_user_sessions(user_id: int) -> list[dict[str, Any]]:
    init_db()
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM chat_sessions WHERE user_id = ? ORDER BY updated_at DESC, id DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_chat_message(
    user_id: int,
    session_id: int,
    role: str,
    content: str,
    tools_used: list | None = None,
    iteration_count: int = 0,
) -> None:
    with get_db() as conn:
        conn.execute(
            "INSERT INTO chat_history (user_id, session_id, role, content, tools_used, iteration_count) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, session_id, role, content, json.dumps(tools_used or []), iteration_count),
        )
        # Auto-title session from first user message if still "New Chat"
        if role == "user":
            sess = conn.execute("SELECT title FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            if sess and sess["title"] == "New Chat":
                short_title = content.strip()[:36] + ("..." if len(content.strip()) > 36 else "")
                conn.execute(
                    "UPDATE chat_sessions SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (short_title, session_id),
                )
            else:
                conn.execute("UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (session_id,))
        conn.commit()


def get_session_messages(session_id: int, user_id: int, limit: int = 30) -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT role, content, tools_used, iteration_count, timestamp
            FROM chat_history
            WHERE session_id = ? AND user_id = ?
            ORDER BY id ASC LIMIT ?
            """,
            (session_id, user_id, limit),
        ).fetchall()
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "tools_used": json.loads(r["tools_used"]),
                "iteration_count": r["iteration_count"],
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]
