"""Offline unit tests for PostgreSQL psycopg -> pg8000 pure-Python driver fallback."""

from __future__ import annotations

import ssl

import pg8000
from sqlalchemy import pool

import backend.db as db_mod


def test_pg8000_imports_and_fallback_selects_pg8000_when_psycopg_pq_unavailable(
    monkeypatch,
) -> None:
    assert pg8000.__version__
    monkeypatch.setattr(db_mod, "_is_psycopg_pq_available", lambda: False)

    raw_url = "postgresql+psycopg://user:pass@db.example.invalid:5432/postgres?sslmode=require&application_name=rg"
    resolved_url, connect_args = db_mod.resolve_engine_url_and_connect_args(raw_url)

    assert resolved_url == "postgresql+pg8000://user:pass@db.example.invalid:5432/postgres?application_name=rg"
    assert "sslmode" not in resolved_url
    assert isinstance(connect_args.get("ssl_context"), ssl.SSLContext)

    # Engine constructs cleanly offline with pg8000 dialect and NullPool override
    engine = db_mod.create_db_engine(raw_url, poolclass=pool.NullPool)
    try:
        assert engine.dialect.driver == "pg8000"
        assert isinstance(engine.pool, pool.NullPool)
    finally:
        engine.dispose()


def test_production_keeps_psycopg_when_available(monkeypatch) -> None:
    monkeypatch.setattr(db_mod, "_is_psycopg_pq_available", lambda: True)

    raw_url = "postgresql+psycopg://user:pass@db.example.invalid:5432/postgres?sslmode=require"
    resolved_url, connect_args = db_mod.resolve_engine_url_and_connect_args(raw_url)

    assert resolved_url == raw_url
    assert connect_args == {}


def test_sslmode_verify_full_enforces_cert_and_hostname_checks(monkeypatch) -> None:
    monkeypatch.setattr(db_mod, "_is_psycopg_pq_available", lambda: False)

    raw_url = "postgresql+psycopg://user:pass@db.example.invalid:5432/postgres?sslmode=verify-full"
    _, connect_args = db_mod.resolve_engine_url_and_connect_args(raw_url)

    ctx = connect_args["ssl_context"]
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.check_hostname is True
    assert ctx.verify_mode == ssl.CERT_REQUIRED


def test_sqlite_urls_remain_unaffected_by_postgres_fallback() -> None:
    url = "sqlite:///:memory:"
    resolved_url, connect_args = db_mod.resolve_engine_url_and_connect_args(url)
    assert resolved_url == url
    assert connect_args == {}

    engine = db_mod.create_db_engine(url)
    try:
        assert engine.dialect.name == "sqlite"
    finally:
        engine.dispose()
