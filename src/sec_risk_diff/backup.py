"""Back up and restore the Postgres database.

The database runs in a Docker container, so the dump is made by the tools
inside it (`docker exec ... pg_dump`) and streamed to a file on your disk. The
dump uses Postgres's custom format: compressed, and restorable selectively.

Restoring never overwrites the live database by accident: it needs an explicit
target name, and restoring over the live one needs ``replace=True``.
"""

from __future__ import annotations

import re
import subprocess
from datetime import datetime
from pathlib import Path

CONTAINER = "sec-risk-diff-pg"
DB_USER = "secrisk"
LIVE_DB = "secrisk"
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


class BackupError(RuntimeError):
    pass


def _run(cmd: list[str], *, stdin=None, stdout=None) -> subprocess.CompletedProcess:
    try:
        done = subprocess.run(cmd, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise BackupError("the docker command was not found") from exc
    if done.returncode != 0:
        raise BackupError(f"{' '.join(cmd[:4])} failed: {done.stderr.decode('utf-8', 'replace').strip()[:400]}")
    return done


def backup(directory: Path, *, container: str = CONTAINER, db: str = LIVE_DB, now: datetime | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    path = directory / f"{db}-{stamp}.dump"
    try:
        with path.open("wb") as out:
            _run(["docker", "exec", container, "pg_dump", "-U", DB_USER, "-Fc", db], stdout=out)
    except BaseException:
        path.unlink(missing_ok=True)  # never leave a truncated dump that looks real
        raise
    if path.stat().st_size == 0:
        path.unlink()
        raise BackupError("pg_dump produced an empty file")
    return path


def restore(dump: Path, target_db: str, *, container: str = CONTAINER, replace: bool = False) -> None:
    if not _NAME.match(target_db):
        raise BackupError(f"'{target_db}' is not a safe database name (lowercase letters, digits, underscores)")
    if target_db == LIVE_DB and not replace:
        raise BackupError(f"'{LIVE_DB}' is the live database; pass replace=True to overwrite it")
    if not dump.exists():
        raise BackupError(f"no such dump file: {dump}")
    exists = _run(
        ["docker", "exec", container, "psql", "-U", DB_USER, "-d", "postgres", "-tAc",
         f"SELECT 1 FROM pg_database WHERE datname = '{target_db}'"],
        stdout=subprocess.PIPE,
    ).stdout.decode().strip()
    if not exists:
        _run(["docker", "exec", container, "createdb", "-U", DB_USER, target_db])
    with dump.open("rb") as handle:
        _run(
            ["docker", "exec", "-i", container, "pg_restore", "-U", DB_USER, "-d", target_db,
             "--clean", "--if-exists", "--no-owner"],
            stdin=handle,
        )
