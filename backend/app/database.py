"""SQLAlchemy engine, request-scoped sessions, and idempotent schema migrations."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.config import get_settings


class Base(DeclarativeBase):
    pass


settings = get_settings()
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


def ensure_schema_migrations_20260904() -> None:
    """Idempotent schema extensions for P0-1..P0-3 rollout.

    We deliberately do not pull Alembic / Flyway; these are a handful of
    ``ALTER TABLE ADD COLUMN`` statements that SQLite handles gracefully.
    Running this function twice on the same database is safe.
    """
    if not settings.database_url.startswith("sqlite"):
        # Non-SQLite backends are out of scope for now. Skip without raising.
        return

    migrations: list[tuple[str, str, str]] = [
        # (table, column, column DDL)
        ("reports", "structured_json", "TEXT"),
        ("analysis_results", "input_fingerprint", "TEXT"),
        ("analysis_results", "config_fingerprint", "TEXT"),
        ("rehearsal_sessions", "analysis_mode", "TEXT"),
    ]

    with engine.begin() as conn:
        for table, column, col_type in migrations:
            rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            existing = {row[1] for row in rows}
            if column in existing:
                continue
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}"))


def get_db() -> Generator[Session, None, None]:
    database = SessionLocal()
    try:
        yield database
    finally:
        database.close()
