import pytest

from sec_risk_diff import chunk_sweep
from sec_risk_diff.chunk import risk_chunks
from tests.test_rag import EMB, LONG, R0, R1, R2, seed


def processed(tmp_path, acc, full):
    d = tmp_path / "0000000001" / acc
    d.mkdir(parents=True)
    (d / "full.txt").write_text(full, encoding="utf-8")
    return tmp_path


class _R:
    def __init__(self, index, start, end):
        self.index, self.start, self.end = index, start, end


QUESTIONS = [
    {"id": "tariffs", "question": "Tariffs and trade disputes can raise component costs", "cik": "0000000001",
     "gold": [{"accession": "A-1", "idx": 0}]},
    {"id": "cyber", "question": "A cybersecurity breach could expose customer data", "cik": "0000000001",
     "gold": [{"accession": "A-1", "idx": 1}]},
]


def test_sweep_scores_each_setting_and_reports_how_many_chunks_it_made(conn, tmp_path):
    full = seed(conn, "0000000001", "A-1", texts=(R0, R1, LONG))
    rows = chunk_sweep.sweep(conn, QUESTIONS, EMB, [(2400, 200), (400, 50)], processed(tmp_path, "A-1", full), header=False)
    assert [(r.max_chars, r.overlap_chars) for r in rows] == [(2400, 200), (400, 50)]
    assert rows[1].chunks > rows[0].chunks          # smaller windows make more chunks (LONG splits)
    assert rows[0].chunks == 2 + len(risk_chunks([_R(0, 0, len(LONG))], LONG, max_chars=2400, overlap_chars=200))  # 2 short risks + LONG split
    assert all(r.metrics.n == 2 and r.metrics.hit[1] == 1.0 for r in rows)


def test_sweep_does_not_change_the_database(conn, tmp_path):
    full = seed(conn, "0000000001", "A-1", texts=(R0, R1, R2))
    before = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    chunk_sweep.sweep(conn, QUESTIONS, EMB, [(300, 30)], processed(tmp_path, "A-1", full), header=False)
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == before == 0


def test_sweep_only_searches_the_questions_own_company(conn, tmp_path):
    seed(conn, "0000000002", "B-1", name="Other", ticker="OTH", texts=(R0, R1))
    full = seed(conn, "0000000001", "A-1", texts=(R0, R1))
    d = tmp_path / "0000000002" / "B-1"
    d.mkdir(parents=True)
    (d / "full.txt").write_text(full, encoding="utf-8")
    processed(tmp_path, "A-1", full)
    rows = chunk_sweep.sweep(conn, QUESTIONS, EMB, [(2400, 200)], tmp_path, header=False)
    assert rows[0].chunks == 2        # company 2 is not in the questions, so its filing is never chunked


def test_a_missing_processed_filing_is_a_clear_error(conn, tmp_path):
    seed(conn, "0000000001", "A-1", texts=(R0,))
    with pytest.raises(FileNotFoundError, match="A-1"):
        chunk_sweep.sweep(conn, QUESTIONS, EMB, [(2400, 200)], tmp_path, header=False)
