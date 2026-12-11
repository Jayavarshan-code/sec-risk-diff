import psycopg
import pytest

from sec_risk_diff import db


def add_filing(conn, acc="0000000001-26-000001", cik="0000000001"):
    conn.execute("INSERT INTO companies (cik) VALUES (%s) ON CONFLICT DO NOTHING", (cik,))
    conn.execute(
        "INSERT INTO filings (accession, cik, form, raw_sha256, raw_path) VALUES (%s, %s, '10-K', 'x', 'p')",
        (acc, cik),
    )
    return acc


def add_risk(conn, acc, idx=0, start=0, end=10):
    return conn.execute(
        "INSERT INTO risks (accession, idx, heading, body, start_offset, end_offset, signature)"
        " VALUES (%s, %s, 'h', 'b', %s, %s, 'bold') RETURNING id",
        (acc, idx, start, end),
    ).fetchone()[0]


def add_run(conn, old, new):
    return conn.execute(
        "INSERT INTO analysis_runs (old_accession, new_accession, model, prompt_sha256)"
        " VALUES (%s, %s, 'm', 'h') RETURNING id", (old, new),
    ).fetchone()[0]


def test_migrate_creates_every_table_and_the_vector_extension(conn):
    counts = db.table_counts(conn)
    assert set(counts) == {"companies", "filings", "risks", "chunks", "embeddings",
                           "analysis_runs", "alignments", "findings", "evidence"}
    assert conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone()


def test_migrate_is_idempotent(conn):
    assert db.migrate(conn) == []
    assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == len(list(db.MIGRATIONS_DIR.glob("*.sql")))


def test_editing_an_applied_migration_is_refused(conn, tmp_path):
    (tmp_path / "001_init.sql").write_text("SELECT 1;")  # differs from what was applied
    with pytest.raises(db.MigrationError, match="changed after it was applied"):
        db.migrate(conn, tmp_path)


def test_a_failing_migration_leaves_no_trace(conn, tmp_path):
    (tmp_path / "001_init.sql").write_text((db.MIGRATIONS_DIR / "001_init.sql").read_text(encoding="utf-8"))
    (tmp_path / "099_bad.sql").write_text("CREATE TABLE half_done (x int); SELECT 1/0;")
    with pytest.raises(psycopg.errors.DivisionByZero):
        db.migrate(conn, tmp_path)
    conn.rollback()
    assert conn.execute("SELECT to_regclass('half_done')").fetchone()[0] is None
    assert conn.execute("SELECT count(*) FROM schema_migrations WHERE version = '099'").fetchone()[0] == 0


def test_bad_migration_names_are_rejected(tmp_path):
    (tmp_path / "init.sql").write_text("SELECT 1;")
    with pytest.raises(db.MigrationError, match="NNN_description"):
        db.migration_files(tmp_path)
    (tmp_path / "init.sql").unlink()
    (tmp_path / "001_a.sql").write_text("SELECT 1;")
    (tmp_path / "001_b.sql").write_text("SELECT 1;")
    with pytest.raises(db.MigrationError, match="share a version"):
        db.migration_files(tmp_path)


def test_a_risk_needs_an_existing_filing(conn):
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        add_risk(conn, "no-such-accession")


def test_risk_offsets_must_be_ordered_and_idx_unique(conn):
    acc = add_filing(conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        add_risk(conn, acc, start=10, end=5)
    conn.rollback()
    acc = add_filing(conn)
    add_risk(conn, acc, idx=0)
    with pytest.raises(psycopg.errors.UniqueViolation):
        add_risk(conn, acc, idx=0)


def test_deleting_a_filing_removes_its_risks_chunks_and_embeddings(conn):
    acc = add_filing(conn)
    rid = add_risk(conn, acc)
    cid = conn.execute(
        "INSERT INTO chunks (accession, risk_id, idx, start_offset, end_offset, text) VALUES (%s, %s, 0, 0, 5, 'hello') RETURNING id",
        (acc, rid),
    ).fetchone()[0]
    conn.execute("INSERT INTO embeddings (chunk_id, embedder, embedding) VALUES (%s, 'e', %s::vector)", (cid, str([0.1] * 768)))
    conn.execute("DELETE FROM filings WHERE accession = %s", (acc,))
    counts = db.table_counts(conn)
    assert counts["risks"] == counts["chunks"] == counts["embeddings"] == 0


def test_embedding_dimension_is_enforced(conn):
    acc = add_filing(conn)
    rid = add_risk(conn, acc)
    cid = conn.execute(
        "INSERT INTO chunks (accession, risk_id, idx, start_offset, end_offset, text) VALUES (%s, %s, 0, 0, 5, 'hello') RETURNING id",
        (acc, rid),
    ).fetchone()[0]
    with pytest.raises(psycopg.errors.DataException):
        conn.execute("INSERT INTO embeddings (chunk_id, embedder, embedding) VALUES (%s, 'e', %s::vector)", (cid, str([0.1] * 256)))


def test_alignment_labels_must_match_which_sides_exist(conn):
    old, new = add_filing(conn, "A-1"), add_filing(conn, "A-2")
    r_old, r_new = add_risk(conn, old), add_risk(conn, new)
    run = add_run(conn, old, new)
    ins = "INSERT INTO alignments (run_id, label, old_risk_id, new_risk_id, score, ratio) VALUES (%s, %s, %s, %s, 0, 0)"
    conn.execute(ins, (run, "modified", r_old, r_new))
    conn.execute(ins, (run, "new", None, r_new))
    conn.execute(ins, (run, "removed", r_old, None))
    for label, o, n in [("modified", r_old, None), ("new", r_old, r_new), ("removed", None, r_new), ("unchanged", None, None), ("renamed", r_old, r_new)]:
        with pytest.raises(psycopg.errors.CheckViolation):
            with conn.transaction():
                conn.execute(ins, (run, label, o, n))


def test_a_run_cannot_compare_a_filing_with_itself(conn):
    acc = add_filing(conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        add_run(conn, acc, acc)


def test_verified_evidence_must_have_a_location_and_unverified_must_not(conn):
    old, new = add_filing(conn, "A-1"), add_filing(conn, "A-2")
    r_new = add_risk(conn, new)
    run = add_run(conn, old, new)
    aid = conn.execute("INSERT INTO alignments (run_id, label, new_risk_id, score, ratio) VALUES (%s, 'new', %s, 0, 0) RETURNING id", (run, r_new)).fetchone()[0]
    fid = conn.execute("INSERT INTO findings (alignment_id, status) VALUES (%s, 'verified') RETURNING id", (aid,)).fetchone()[0]
    ins = "INSERT INTO evidence (finding_id, side, quote, verified, start_offset, end_offset) VALUES (%s, 'new', 'q', %s, %s, %s)"
    conn.execute(ins, (fid, True, 1, 5))
    conn.execute(ins, (fid, False, None, None))
    for verified, s, e in [(True, None, None), (False, 1, 5), (True, 1, None)]:
        with pytest.raises(psycopg.errors.CheckViolation):
            with conn.transaction():
                conn.execute(ins, (fid, verified, s, e))


def test_finding_status_and_significance_are_restricted_and_one_per_alignment(conn):
    old, new = add_filing(conn, "A-1"), add_filing(conn, "A-2")
    r_new = add_risk(conn, new)
    run = add_run(conn, old, new)
    aid = conn.execute("INSERT INTO alignments (run_id, label, new_risk_id, score, ratio) VALUES (%s, 'new', %s, 0, 0) RETURNING id", (run, r_new)).fetchone()[0]
    with pytest.raises(psycopg.errors.CheckViolation):
        with conn.transaction():
            conn.execute("INSERT INTO findings (alignment_id, status) VALUES (%s, 'great')", (aid,))
    with pytest.raises(psycopg.errors.CheckViolation):
        with conn.transaction():
            conn.execute("INSERT INTO findings (alignment_id, status, significance) VALUES (%s, 'verified', 'critical')", (aid,))
    conn.execute("INSERT INTO findings (alignment_id, status, significance) VALUES (%s, 'verified', 'high')", (aid,))
    with pytest.raises(psycopg.errors.UniqueViolation):
        with conn.transaction():
            conn.execute("INSERT INTO findings (alignment_id, status) VALUES (%s, 'verified')", (aid,))


def test_full_text_column_is_generated_and_searchable(conn):
    acc = add_filing(conn)
    rid = add_risk(conn, acc)
    conn.execute(
        "INSERT INTO chunks (accession, risk_id, idx, start_offset, end_offset, text) VALUES (%s, %s, 0, 0, 9, 'Tariffs raise component costs')",
        (acc, rid),
    )
    hit = conn.execute("SELECT count(*) FROM chunks WHERE tsv @@ websearch_to_tsquery('english', 'tariff')").fetchone()[0]
    assert hit == 1  # stemming: 'tariff' matches 'Tariffs'
