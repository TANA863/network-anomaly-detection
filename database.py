"""SQLite persistence for Nightwatch accounts."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

ITERATIONS = 600_000
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _db_path() -> Path:
    configured = os.environ.get("NIGHTWATCH_DB_PATH", "nightwatch.sqlite3")
    path = Path(configured).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(_db_path(), timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        yield connection
        connection.commit()
    finally:
        connection.close()


def initialize_database() -> None:
    with _connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash BLOB NOT NULL,
                password_salt BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )


def validate_signup(email: str, password: str, confirm: str) -> str | None:
    normalized = email.strip().lower()
    if not EMAIL_RE.fullmatch(normalized):
        return "Жарамды электрондық пошта енгізіңіз."
    if len(password) < 10:
        return "Құпиясөз кемінде 10 таңбадан тұруы керек."
    if len(password) > 256:
        return "Құпиясөз тым ұзын (ең көбі 256 таңба)."
    if password != confirm:
        return "Құпиясөздер сәйкес келмейді."
    return None


def create_user(email: str, password: str) -> bool:
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    try:
        with _connect() as connection:
            connection.execute(
                "INSERT INTO users (email, password_hash, password_salt) VALUES (?, ?, ?)",
                (email.strip().lower(), password_hash, salt),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def authenticate(email: str, password: str) -> str | None:
    normalized = email.strip().lower()
    with _connect() as connection:
        user = connection.execute(
            "SELECT email, password_hash, password_salt FROM users WHERE email = ?",
            (normalized,),
        ).fetchone()
    if user is None:
        # Do comparable work for unknown accounts to reduce timing differences.
        hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"nightwatch-invalid-salt", ITERATIONS)
        return None
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), user["password_salt"], ITERATIONS)
    return user["email"] if hmac.compare_digest(candidate, user["password_hash"]) else None
