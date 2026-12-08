"""Supabase Auth and activity helpers for the Streamlit app."""

from __future__ import annotations

import os
import re
from typing import Any

EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def get_supabase_config() -> tuple[str, str] | None:
    """Read the project URL and publishable key from Streamlit secrets or env."""
    try:
        url = key = None
        import streamlit as st

        if "supabase" in st.secrets:
            section = st.secrets["supabase"]
            url = section.get("url")
            key = section.get("publishable_key")
        else:
            key = None
    except Exception:
        url = key = None

    url = url or os.environ.get("SUPABASE_URL")
    key = key or os.environ.get("SUPABASE_PUBLISHABLE_KEY") or os.environ.get("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    return str(url).rstrip("/"), str(key)


def create_supabase_client(url: str, publishable_key: str) -> Any:
    from supabase import create_client

    return create_client(url, publishable_key)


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


def log_activity(client: Any, event: str) -> None:
    """Record an authenticated login or logout; the database enforces ownership."""
    if event not in {"login", "logout"}:
        raise ValueError("Unsupported activity event")
    user_response = client.auth.get_user()
    user = getattr(user_response, "user", None)
    if user is None:
        return
    client.table("activity_events").insert(
        {"user_id": user.id, "email": user.email, "event": event}
    ).execute()
