import shutil
import subprocess
from datetime import datetime

import psycopg
import pytest

from sec_risk_diff import backup, db


def _container_up():
    if not shutil.which("docker"):
        return False
    out = subprocess.run(["docker", "ps", "--filter", f"name={backup.CONTAINER}", "--format", "{{.Names}}"], capture_output=True)
    return backup.CONTAINER.encode() in out.stdout


needs_container = pytest.mark.skipif(not _container_up(), reason="the Postgres container is not running")


def test_unsafe_target_names_are_refused_before_anything_runs(tmp_path):
    dump = tmp_path / "x.dump"
    dump.write_bytes(b"x")
    for bad in ["a; DROP DATABASE secrisk", "Upper", "1abc", "", "a-b"]:
        with pytest.raises(backup.BackupError, match="not a safe"):
            backup.restore(dump, bad)


def test_restoring_over_the_live_database_needs_an_explicit_flag(tmp_path):
    dump = tmp_path / "x.dump"
    dump.write_bytes(b"x")
    with pytest.raises(backup.BackupError, match="live database"):
        backup.restore(dump, backup.LIVE_DB)


def test_missing_dump_is_reported(tmp_path):
    with pytest.raises(backup.BackupError, match="no such dump"):
        backup.restore(tmp_path / "nope.dump", "scratch_db")


def test_a_failed_backup_leaves_no_file_behind(tmp_path):
    with pytest.raises(backup.BackupError):
        backup.backup(tmp_path, container="no-such-container-xyz")
    assert list(tmp_path.iterdir()) == []


@needs_container
def test_backup_then_restore_into_a_scratch_database_reproduces_the_data(conn, pg_url, tmp_path):
    conn.execute("INSERT INTO companies (cik, name) VALUES ('99', 'Backup Test Co')")
    conn.commit()
    dbname = psycopg.conninfo.conninfo_to_dict(pg_url)["dbname"]
    path = backup.backup(tmp_path, db=dbname, now=datetime(2026, 1, 2, 3, 4, 5))
    assert path.name == f"{dbname}-20260102-030405.dump" and path.stat().st_size > 0
    scratch = "restore_check_" + dbname[-8:]
    try:
        backup.restore(path, scratch)
        info = psycopg.conninfo.conninfo_to_dict(pg_url)
        info["dbname"] = scratch
        with psycopg.connect(psycopg.conninfo.make_conninfo(**info)) as other:
            assert other.execute("SELECT name FROM companies WHERE cik = '99'").fetchone() == ("Backup Test Co",)
            assert other.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == len(list(db.MIGRATIONS_DIR.glob("*.sql")))
    finally:
        subprocess.run(["docker", "exec", backup.CONTAINER, "dropdb", "-U", backup.DB_USER, "--if-exists", scratch], capture_output=True)
