"""Registration and login (salted scrypt hashes, lockout after repeated failures).

Passwords are never stored or logged: only a random salt and a scrypt hash.
Login errors are deliberately generic so nobody can discover which usernames exist.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
from dataclasses import dataclass

from src import config
from src.memory.db import db

_USERNAME = re.compile(r"^[A-Za-z0-9_.\-]{3,32}$")
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}
_DUMMY_SALT = b"\x00" * 16
GENERIC_LOGIN_ERROR = "Invalid username or password."


class AuthError(Exception):
    """Raised with a message that is safe to show to the user."""


@dataclass(frozen=True)
class User:
    id: int
    username: str
    display_name: str


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT).hex()


def validate_password(password: str, username: str = "") -> None:
    if len(password) < config.MIN_PASSWORD_LEN:
        raise AuthError(f"Password must be at least {config.MIN_PASSWORD_LEN} characters.")
    if username and password.lower() == username.lower():
        raise AuthError("Password must be different from the username.")
    if password.isdigit() or password.isalpha():
        raise AuthError("Password must mix letters and numbers (or symbols).")


def register(username: str, password: str, display_name: str | None = None) -> User:
    username = (username or "").strip()
    if not _USERNAME.match(username):
        raise AuthError("Username must be 3-32 characters: letters, digits, '_', '.', '-'.")
    validate_password(password, username)
    display = (display_name or username).strip()[:60] or username
    salt = os.urandom(16)
    with db() as conn:
        exists = conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
        if exists:
            raise AuthError("This username is already taken.")
        cur = conn.execute(
            "INSERT INTO users (username, display_name, password_hash, salt, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (username, display, _hash(password, salt), salt.hex(), time.time()),
        )
        return User(cur.lastrowid, username, display)


def login(username: str, password: str) -> User:
    username = (username or "").strip()
    now = time.time()
    error: str | None = None
    user: User | None = None

    # NOTE: never raise inside the `with db()` block - that would roll back the
    # failed-attempt counter. Decide first, commit, then raise.
    with db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row is None:
            _hash(password or "", _DUMMY_SALT)  # same cost as a real check
            error = GENERIC_LOGIN_ERROR
        elif row["locked_until"] > now:
            error = f"Too many failed attempts. Try again in {int(row['locked_until'] - now) + 1} seconds."
        elif not hmac.compare_digest(
            row["password_hash"], _hash(password or "", bytes.fromhex(row["salt"]))
        ):
            attempts = row["failed_attempts"] + 1
            locked = now + config.LOCKOUT_SECONDS if attempts >= config.MAX_LOGIN_ATTEMPTS else 0
            conn.execute(
                "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                (0 if locked else attempts, locked, row["id"]),
            )
            error = (f"Too many failed attempts. Account locked for {config.LOCKOUT_SECONDS} seconds."
                     if locked else GENERIC_LOGIN_ERROR)
        else:
            conn.execute(
                "UPDATE users SET failed_attempts = 0, locked_until = 0, last_login = ? WHERE id = ?",
                (now, row["id"]),
            )
            user = User(row["id"], row["username"], row["display_name"])

    if error is not None or user is None:
        raise AuthError(error or GENERIC_LOGIN_ERROR)
    return user


def change_password(user_id: int, old_password: str, new_password: str) -> None:
    with db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise AuthError("Unknown user.")
        if not hmac.compare_digest(row["password_hash"], _hash(old_password, bytes.fromhex(row["salt"]))):
            raise AuthError("Current password is wrong.")
        validate_password(new_password, row["username"])
        salt = os.urandom(16)
        conn.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?",
                     (_hash(new_password, salt), salt.hex(), user_id))
