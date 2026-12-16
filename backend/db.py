"""Phase 9: SQLAlchemy 2.x relational database connection and session lifecycle.

Supports Supabase PostgreSQL via ``DATABASE_URL=postgresql+psycopg://...`` in
production/staging and a gitignored local SQLite fallback for safe offline
development and automated pytest suites.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

from fastapi import Request
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

DEFAULT_LOCAL_DATABASE_URL = "sqlite:///./artifacts/retinaguard_dev.db"


class Base(DeclarativeBase):
    """Base declarative class for all RetinaGuard SQLAlchemy 2.x models."""


def get_database_url(explicit_url: str | None = None) -> str:
    """Resolve database connection URL from explicit override or environment."""
    raw = (explicit_url or os.environ.get("DATABASE_URL") or "").strip()
    if raw:
        return raw
    return DEFAULT_LOCAL_DATABASE_URL


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy 2.x Engine for PostgreSQL or SQLite."""
    url = get_database_url(database_url)
    kwargs: dict[str, Any] = {"future": True}

    if url.startswith("sqlite"):
        if url != "sqlite:///:memory:" and "mode=memory" not in url:
            sqlite_file = url.replace("sqlite:///", "", 1)
            Path(sqlite_file).parent.mkdir(parents=True, exist_ok=True)
        else:
            kwargs["poolclass"] = StaticPool
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        # PostgreSQL / Supabase connection hygiene
        kwargs["pool_pre_ping"] = True
        kwargs["pool_recycle"] = 1800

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
