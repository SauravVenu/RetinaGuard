"""Phase 9: SQLAlchemy 2.x relational database connection and session lifecycle.

Supports Supabase PostgreSQL via ``DATABASE_URL=postgresql+psycopg://...`` in
production/staging, with an automatic pure-Python ``pg8000`` in-memory fallback
when ``psycopg``'s native libpq wrapper cannot be loaded (e.g., Windows
Application Control), plus a gitignored local SQLite fallback for offline
development and automated pytest suites.
"""

from __future__ import annotations

from collections.abc import Generator
import os
from pathlib import Path
import ssl
from typing import Any, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import Request
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import Pool, StaticPool

DEFAULT_LOCAL_DATABASE_URL = "sqlite:///./artifacts/retinaguard_dev.db"


class Base(DeclarativeBase):
    """Base declarative class for all RetinaGuard SQLAlchemy 2.x models."""


def get_database_url(explicit_url: str | None = None) -> str:
    """Resolve database connection URL from explicit override or environment."""
    raw = (explicit_url or os.environ.get("DATABASE_URL") or "").strip()
    if raw:
        return raw
    return DEFAULT_LOCAL_DATABASE_URL


def _is_psycopg_pq_available() -> bool:
    """Return True if psycopg can load its native/libpq wrapper, False on ImportError."""
    try:
        import psycopg  # noqa: F401
        from psycopg import pq  # noqa: F401

        return pq is not None
    except ImportError:
        return False


def _translate_postgres_url_for_pg8000(url: str) -> tuple[str, dict[str, Any]]:
    """Convert a ``postgresql+psycopg://`` URL into a ``postgresql+pg8000://`` URL + SSL connect_args."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme in ("postgresql+psycopg", "postgresql", "postgres"):
        new_scheme = "postgresql+pg8000"
    else:
        new_scheme = parts.scheme

    connect_args: dict[str, Any] = {}
    filtered_query: list[tuple[str, str]] = []
    sslmode: Optional[str] = None
    for k, v in parse_qsl(parts.query, keep_blank_values=True):
        if k.lower() == "sslmode":
            sslmode = v.strip().lower()
        else:
            filtered_query.append((k, v))

    if sslmode in ("require", "verify-ca", "verify-full", "prefer"):
        ssl_ctx = ssl.create_default_context()
        if sslmode in ("require", "prefer"):
            # Matches libpq sslmode=require (TLS encryption without hostname/CA pinning)
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
        connect_args["ssl_context"] = ssl_ctx

    translated = urlunsplit(
        (new_scheme, parts.netloc, parts.path, urlencode(filtered_query), parts.fragment)
    )
    return translated, connect_args


def resolve_engine_url_and_connect_args(url: str) -> tuple[str, dict[str, Any]]:
    """Resolve effective SQLAlchemy URL and connect_args, falling back to pg8000 only if psycopg pq fails to import."""
    lower = url.lower()
    if lower.startswith(("postgresql+psycopg://", "postgresql://", "postgres://")):
        if not _is_psycopg_pq_available():
            try:
                import pg8000  # noqa: F401
            except ImportError:
                return url, {}
            return _translate_postgres_url_for_pg8000(url)
    return url, {}


def create_db_engine(
    database_url: str | None = None,
    *,
    poolclass: type[Pool] | None = None,
) -> Engine:
    """Create a configured SQLAlchemy 2.x Engine for PostgreSQL (psycopg / pg8000 fallback) or SQLite."""
    raw_url = get_database_url(database_url)
    url, extra_connect_args = resolve_engine_url_and_connect_args(raw_url)
    kwargs: dict[str, Any] = {"future": True}

    if url.startswith("sqlite"):
        if url != "sqlite:///:memory:" and "mode=memory" not in url:
            sqlite_file = url.replace("sqlite:///", "", 1)
            Path(sqlite_file).parent.mkdir(parents=True, exist_ok=True)
        elif poolclass is None:
            kwargs["poolclass"] = StaticPool
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        # PostgreSQL / Supabase connection hygiene
        kwargs["pool_pre_ping"] = True
        kwargs["pool_recycle"] = 1800
        if extra_connect_args:
            kwargs["connect_args"] = extra_connect_args

    if poolclass is not None:
        kwargs["poolclass"] = poolclass

    engine = create_engine(url, **kwargs)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to the given Engine."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def init_db_schema(engine: Engine) -> None:
    """Create database tables if they do not exist (used for local dev/tests; use Alembic in prod)."""
    import backend.models  # noqa: F401 — ensure models are registered on Base.metadata

    Base.metadata.create_all(bind=engine)


def ensure_default_hospital(session: Session) -> None:
    """Ensure a default hospital tenant exists for local development if none is present."""
    from backend.models import Hospital

    code = os.environ.get("RETINAGUARD_DEFAULT_HOSPITAL_CODE", "RG-CLINIC").strip() or "RG-CLINIC"
    name = (
        os.environ.get("RETINAGUARD_DEFAULT_HOSPITAL_NAME", "RetinaGuard Clinical Center").strip()
        or "RetinaGuard Clinical Center"
    )
    existing = session.query(Hospital).filter(Hospital.code == code).first()
    if existing is None:
        session.add(Hospital(code=code, name=name))
        session.commit()


def get_db(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a per-request SQLAlchemy Session."""
    session_factory: sessionmaker[Session] = request.app.state.db_session_factory
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
