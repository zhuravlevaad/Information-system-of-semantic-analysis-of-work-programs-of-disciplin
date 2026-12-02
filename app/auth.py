from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import Request

from .config import DATABASE_PATH
from .db import get_conn

COOKIE_NAME = "rpd_session"
SESSION_SECONDS = 8 * 60 * 60  # сессия живёт 8 часов

ROLE_USER = "user"
ROLE_ADMIN = "admin"

# Стартовые учётные записи: (логин, пароль, роль). Создаются, только если такого логина ещё нет.
DEFAULT_USERS = (
    ("admin", "1234", ROLE_ADMIN),
    ("user", "1234", ROLE_USER),
)

_PBKDF2_ITERATIONS = 200_000
_secret_cache: bytes | None = None


# ---- пароли ------------------------------------------------------------------

def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return "pbkdf2_sha256${}${}${}".format(
        _PBKDF2_ITERATIONS,
        base64.b64encode(salt).decode("ascii"),
        base64.b64encode(digest).decode("ascii"),
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt_b64, digest_b64 = stored.split("$")
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


_DUMMY_HASH = hash_password("dummy-password")  # чтобы время ответа не выдавало, что такого логина нет


# ---- таблица users ---------------------------------------------------------------

def init_users() -> None:
    """Создаёт таблицу users и две стартовые учётные записи (admin и user)."""
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                login TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'admin')),
                created_at TEXT NOT NULL
            )
            """
        )
        for login, password, role in DEFAULT_USERS:
            exists = conn.execute("SELECT 1 FROM users WHERE login = ?", (login,)).fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO users(login, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                    (login, hash_password(password), role, datetime.now(timezone.utc).isoformat()),
                )


def get_user(login: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT id, login, role FROM users WHERE login = ?", (login,)).fetchone()
    return dict(row) if row else None


def authenticate(login: str, password: str) -> dict[str, Any] | None:
    """Возвращает пользователя, если логин и пароль верные, иначе None."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, login, role, password_hash FROM users WHERE login = ?", (login,)
        ).fetchone()
    if row is None:
        verify_password(password, _DUMMY_HASH)
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return {"id": row["id"], "login": row["login"], "role": row["role"]}


# ---- сессия (подписанный cookie) ------------------------------------------------

def _secret() -> bytes:
    """Ключ подписи: из SECRET_KEY в .env, иначе создаётся один раз и хранится в data/secret.key."""
    global _secret_cache
    if _secret_cache is not None:
        return _secret_cache
    env_key = os.getenv("SECRET_KEY", "").strip()
    if env_key:
        _secret_cache = env_key.encode("utf-8")
        return _secret_cache
    path = DATABASE_PATH.parent / "secret.key"
    if path.exists():
        _secret_cache = path.read_text(encoding="utf-8").strip().encode("utf-8")
    else:
        key = secrets.token_hex(32)
        path.write_text(key, encoding="utf-8")
        _secret_cache = key.encode("utf-8")
    return _secret_cache


def _sign(payload: str) -> str:
    return hmac.new(_secret(), payload.encode("ascii"), hashlib.sha256).hexdigest()


def make_token(login: str) -> str:
    data = json.dumps({"u": login, "e": int(time.time()) + SESSION_SECONDS}, separators=(",", ":"))
    payload = base64.urlsafe_b64encode(data.encode("utf-8")).decode("ascii")
    return f"{payload}.{_sign(payload)}"


def read_token(token: str | None) -> str | None:
    """Логин из cookie, если подпись верна и срок не истёк, иначе None."""
    if not token or "." not in token:
        return None
    payload, _, signature = token.rpartition(".")
    if not hmac.compare_digest(signature, _sign(payload)):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")).decode("utf-8"))
        if int(data["e"]) < time.time():
            return None
        return str(data["u"])
    except (ValueError, KeyError, TypeError):
        return None


def user_from_request(request: Request) -> dict[str, Any] | None:
    login = read_token(request.cookies.get(COOKIE_NAME))
    return get_user(login) if login else None
