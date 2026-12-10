"""Postgres access and schema migrations.

Migrations are plain SQL files in db/migrations, named NNN_description.sql and
applied in order, each inside one transaction and recorded in
``schema_migrations``. A file that has already been applied is never run
again, and an applied file that has since been edited is reported rather than
silently ignored: change the schema with a new migration, not by editing an
old one.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import psycopg
from dotenv import dotenv_values

from . import config

MIGRATIONS_DIR = config.PROJECT_ROOT / "db" / "migrations"
_NAME = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")


class DatabaseNotConfigured(RuntimeError):
    pass


class MigrationError(RuntimeError):
    pass


def database_url(env_file: Path | None = None) -> str:
    url = dotenv_values(env_file or config.DEFAULT_ENV_FILE).get("DATABASE_URL")
    if not url:
        raise DatabaseNotConfigured(
            "DATABASE_URL is not set. Add it to .env, e.g. "
            "DATABASE_URL=postgresql://user:password@127.0.0.1:5443/secrisk"
        )
    return url


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or database_url(), connect_timeout=5)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def migration_files(directory: Path = MIGRATIONS_DIR) -> list[tuple[str, Path]]:
    files = sorted(p for p in directory.glob("*.sql"))
    bad = [p.name for p in files if not _NAME.match(p.name)]
    if bad:
        raise MigrationError(f"migration files must be named NNN_description.sql: {bad}")
    versions = [p.name[:3] for p in files]
    if len(set(versions)) != len(versions):
        raise MigrationError("two migrations share a version number")
    return [(p.name[:3], p) for p in files]


def migrate(conn: psycopg.Connection, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every pending migration; return the versions applied this call."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version TEXT PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL,"
        " applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
    )
    conn.commit()
    done = {v: s for v, s in conn.execute("SELECT version, sha256 FROM schema_migrations")}
    conn.commit()  # end the read's transaction, so each migration below is a real, committed transaction
    applied: list[str] = []
    for version, path in migration_files(directory):
        sql = path.read_text(encoding="utf-8")
        if version in done:
            if done[version] != _sha(sql):
                raise MigrationError(
                    f"migration {path.name} was changed after it was applied; add a new migration instead"
                )
            continue
        with conn.transaction():
            conn.execute(sql)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, sha256) VALUES (%s, %s, %s)",
                (version, path.name, _sha(sql)),
            )
        applied.append(version)
    return applied


def table_counts(conn: psycopg.Connection) -> dict[str, int]:
    tables = ["companies", "filings", "risks", "chunks", "embeddings",
              "analysis_runs", "alignments", "findings", "evidence"]
    return {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
