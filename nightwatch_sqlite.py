"""Local SQLite accounts, access control, audit trail, and uploaded-file archive."""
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

EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
DB_PATH = Path(os.environ.get("NIGHTWATCH_DB_PATH", Path(__file__).parent / "data" / "nightwatch.sqlite3"))
ADMIN_EMAIL = os.environ.get("NIGHTWATCH_ADMIN_EMAIL", "zhasulanovna007@gmail.com").strip().lower()
ADMIN_SETUP_KEY = os.environ.get("NIGHTWATCH_ADMIN_SETUP_KEY", "")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    try:
        yield db
        db.commit()
    finally:
        db.close()


def initialize() -> None:
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
          id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE COLLATE NOCASE,
          password_hash TEXT NOT NULL, salt TEXT NOT NULL,
          role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('user','admin')),
          is_blocked INTEGER NOT NULL DEFAULT 0 CHECK(is_blocked IN (0,1)),
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f','now'))
        );
        CREATE TABLE IF NOT EXISTS activity_events (
          id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
          email TEXT NOT NULL, event TEXT NOT NULL,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f','now')),
          details TEXT
        );
        CREATE TABLE IF NOT EXISTS uploads (
          id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
          email TEXT NOT NULL, filename TEXT NOT NULL, sha256 TEXT NOT NULL,
          byte_count INTEGER NOT NULL, file_data BLOB NOT NULL,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f','now')),
          UNIQUE(user_id, sha256)
        );
        CREATE INDEX IF NOT EXISTS events_time_idx ON activity_events(created_at DESC);
        CREATE INDEX IF NOT EXISTS uploads_time_idx ON uploads(created_at DESC);
        """)


def _password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 310_000).hex()


def validate_signup(email: str, password: str, confirm: str) -> str | None:
    email = email.strip().lower()
    if not EMAIL_RE.fullmatch(email): return "Жарамды электрондық пошта енгізіңіз."
    if len(password) < 10: return "Құпиясөз кемінде 10 таңбадан тұруы керек."
    if len(password) > 256: return "Құпиясөз тым ұзын (ең көбі 256 таңба)."
    if password != confirm: return "Құпиясөздер сәйкес келмейді."
    return None


def create_user(email: str, password: str, admin_key: str = "") -> tuple[dict | None, str | None]:
    email = email.strip().lower()
    salt = secrets.token_hex(16)
    wants_admin = email == ADMIN_EMAIL
    has_admin_key = bool(ADMIN_SETUP_KEY) and hmac.compare_digest(admin_key, ADMIN_SETUP_KEY)
    # Registration is open: the setup key only opts the configured admin email
    # into the admin role. Without it, that account is a regular user.
    role = "admin" if wants_admin and has_admin_key else "user"
    with connect() as db:
        try:
            cur = db.execute("INSERT INTO users(email,password_hash,salt,role) VALUES(?,?,?,?)",
                             (email, _password(password, salt), salt, role))
        except sqlite3.IntegrityError:
            return None, "Бұл пошта бұрын тіркелген."
        user_id = cur.lastrowid
        db.execute("INSERT INTO activity_events(user_id,email,event) VALUES(?,?,?)", (user_id,email,"signup"))
        return {"id": user_id, "email": email, "role": role}, None


def authenticate(email: str, password: str) -> tuple[dict | None, str]:
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE email=? COLLATE NOCASE", (email.strip().lower(),)).fetchone()
        if not row or not hmac.compare_digest(_password(password, row["salt"]), row["password_hash"]):
            return None, "Пошта немесе құпиясөз қате."
        if row["is_blocked"]:
            db.execute("INSERT INTO activity_events(user_id,email,event) VALUES(?,?,?)", (row["id"],row["email"],"blocked_login"))
            return None, "Бұл аккаунтқа кіруді әкімші уақытша жапқан."
        db.execute("INSERT INTO activity_events(user_id,email,event) VALUES(?,?,?)", (row["id"],row["email"],"login"))
        return {"id": row["id"], "email": row["email"], "role": row["role"]}, ""


def log_activity(user: dict, event: str, details: str | None = None) -> None:
    with connect() as db:
        db.execute("INSERT INTO activity_events(user_id,email,event,details) VALUES(?,?,?,?)",
                   (user["id"], user["email"], event, details))


def store_upload(user: dict, filename: str, payload: bytes) -> bool:
    digest = hashlib.sha256(payload).hexdigest()
    with connect() as db:
        cur = db.execute("INSERT OR IGNORE INTO uploads(user_id,email,filename,sha256,byte_count,file_data) VALUES(?,?,?,?,?,?)",
                         (user["id"],user["email"],filename,digest,len(payload),sqlite3.Binary(payload)))
        if cur.rowcount:
            db.execute("INSERT INTO activity_events(user_id,email,event,details) VALUES(?,?,?,?)",
                       (user["id"],user["email"],"upload",f"{filename} · {len(payload)} bytes · sha256:{digest}"))
            return True
    return False


def admin_snapshot() -> tuple[list[dict], list[dict], list[dict]]:
    with connect() as db:
        users = [dict(r) for r in db.execute("SELECT id,email,role,is_blocked,created_at FROM users ORDER BY created_at DESC")]
        events = [dict(r) for r in db.execute("SELECT email,event,created_at,details FROM activity_events ORDER BY id DESC LIMIT 500")]
        uploads = [dict(r) for r in db.execute("SELECT id,email,filename,byte_count,sha256,created_at FROM uploads ORDER BY id DESC LIMIT 300")]
    return users, events, uploads


def fetch_upload(upload_id: int) -> tuple[str, bytes] | None:
    with connect() as db:
        row = db.execute("SELECT filename,file_data FROM uploads WHERE id=?", (upload_id,)).fetchone()
    return (row["filename"], bytes(row["file_data"])) if row else None


def set_blocked(admin: dict, user_id: int, blocked: bool) -> None:
    if admin.get("role") != "admin": raise PermissionError("Admin access required")
    with connect() as db:
        row = db.execute("SELECT id,email,role FROM users WHERE id=?", (user_id,)).fetchone()
        if not row: return
        if row["role"] == "admin": raise ValueError("Әкімші аккаунтын бұл жерден бұғаттауға болмайды.")
        db.execute("UPDATE users SET is_blocked=? WHERE id=?", (int(blocked),user_id))
        db.execute("INSERT INTO activity_events(user_id,email,event,details) VALUES(?,?,?,?)",
                   (admin["id"],admin["email"],"access_blocked" if blocked else "access_restored",row["email"]))


def delete_upload(admin: dict, upload_id: int) -> None:
    if admin.get("role") != "admin": raise PermissionError("Admin access required")
    with connect() as db:
        row = db.execute("SELECT email,filename FROM uploads WHERE id=?", (upload_id,)).fetchone()
        if row:
            db.execute("DELETE FROM uploads WHERE id=?", (upload_id,))
            db.execute("INSERT INTO activity_events(user_id,email,event,details) VALUES(?,?,?,?)",
                       (admin["id"],admin["email"],"upload_deleted",f"{row['email']} · {row['filename']}"))


initialize()
