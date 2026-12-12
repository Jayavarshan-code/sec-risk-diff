"""Search planning: modes, filing choice, naming companies in a question, and reranking."""

import numpy as np
import pytest

from sec_risk_diff import rag_index, search
from sec_risk_diff.retrieve import Hit
from tests.test_rag import EMB, R0, R1, R2, index_all, seed

COMPANIES = [("111", "AAPL", "Apple Inc."), ("222", "MSFT", "MICROSOFT CORP"), ("333", "JPM", "JPMORGAN CHASE & CO"), ("444", None, None)]


def hit(cid, acc="A", cik="1", date="2026-01-01", idx=0):
    return Hit(cid, acc, cik, date, "Co", "CO", idx, "Cat", "Heading", 0, 10, f"text {cid}", 0.5, "vector")


# ---- who the question is about --------------------------------------------------------------

def test_companies_are_found_by_name_or_capital_ticker_in_order_of_mention():
    assert search.mentioned_companies("How does Microsoft compare with Apple on AI?", COMPANIES) == ["222", "111"]
    assert search.mentioned_companies("what does AAPL say", COMPANIES) == ["111"]
    assert search.mentioned_companies("what does jpmorgan say", COMPANIES) == ["333"]


def test_ordinary_words_are_not_taken_for_companies():
    assert search.mentioned_companies("Is there any risk from an apple harvest? all of it?", COMPANIES) == ["111"]  # a name is a name
    assert search.mentioned_companies("what about all the tariffs and the corp?", COMPANIES) == []   # 'corp'/'all' are not names
    assert search.mentioned_companies("anything on msft or jpm", COMPANIES) == []  # a ticker must be written in capitals


# ---- which filing ---------------------------------------------------------------------------

@pytest.mark.parametrize("q,hint", [
    ("What does the latest 10-K say about tariffs?", "latest"),
    ("in the most recent filing", "latest"),
    ("What did it say last year about tariffs?", "previous"),
    ("risks in the 2025 report", "2025"),
    ("what does the latest 10-K say, as of 2026?", "latest"),     # words win over a stray year
    ("What changed this year versus last year?", None),      # a comparison needs both
    ("compare 2025 and 2026", None),
    ("what are the tariff risks", None),
])
def test_filing_hint_from_words(q, hint):
    assert search.parse_filing_hint(q) == hint


def test_balance_alternates_companies_and_stops_at_k():
    a, b = [hit(1), hit(2), hit(3)], [hit(11), hit(12)]
    assert [h.chunk_id for h in search.balance([a, b], 4)] == [1, 11, 2, 12]
    assert [h.chunk_id for h in search.balance([a, b], 5)] == [1, 11, 2, 12, 3]
    assert [h.chunk_id for h in search.balance([a, []], 2)] == [1, 2]


# ---- reranking -------------------------------------------------------------------------------

def test_mmr_prefers_a_different_passage_over_a_near_duplicate():
    q = np.array([1.0, 0.0], dtype=np.float32)
    vecs = {1: np.array([1.0, 0.0], dtype=np.float32), 2: np.array([0.99, 0.05], dtype=np.float32), 3: np.array([0.6, 0.8], dtype=np.float32)}
    hits = [hit(1), hit(2), hit(3)]
    assert [h.chunk_id for h in search.mmr(hits, vecs, q, 2, lam=0.3)] == [1, 3]
    assert [h.chunk_id for h in search.mmr(hits, vecs, q, 2, lam=1.0)] == [1, 2]   # lam=1 is plain relevance


def test_mmr_keeps_hits_it_has_no_vector_for_instead_of_losing_them():
    q = np.array([1.0, 0.0], dtype=np.float32)
    out = search.mmr([hit(1), hit(9)], {1: q}, q, 2)
    assert [h.chunk_id for h in out] == [1, 9]


# ---- against a real database -----------------------------------------------------------------

@pytest.fixture()
def corpus(conn):
    """Apple with two years, Microsoft with one; every text is distinct."""
    fulls = {}
    fulls["A25"] = seed(conn, "111", "A25", "Apple Inc.", "AAPL", texts=(R0, R1), report="2025-09-27")
    fulls["A26"] = seed(conn, "111", "A26", "Apple Inc.", "AAPL", texts=(R0 + " Added detail about tariff refunds.", R1), report="2026-09-26")
    fulls["M26"] = seed(conn, "222", "M26", "MICROSOFT CORP", "MSFT", texts=(R2, R0), report="2026-06-30")
    for acc, full in fulls.items():
        index_all(conn, full, acc=acc)
    return conn


def searcher(conn, **kw):
    return search.Searcher(conn, EMB, rag_index.recipe_name(EMB, False), **kw)


def test_latest_filing_only_returns_each_companys_newest(corpus):
    hits = searcher(corpus, filing="latest")("tariffs and trade disputes raise component costs", 10)
    assert {h.accession for h in hits} == {"A26", "M26"}


def test_previous_filing_and_year_filters(corpus):
    assert {h.accession for h in searcher(corpus, filing="previous")("tariffs", 10, "AAPL")} == {"A25"}
    assert {h.accession for h in searcher(corpus, filing="2025")("tariffs", 10)} == {"A25"}


def test_the_words_of_the_question_choose_the_filing_when_no_option_is_given(corpus):
    s = searcher(corpus)
    assert {h.accession for h in s("What does the latest filing say about tariffs?", 10, "AAPL")} == {"A26"}
    assert "latest filing" in s.last_scope


def test_the_option_beats_the_words(corpus):
    s = searcher(corpus, filing="previous")
    assert {h.accession for h in s("What does the latest filing say about tariffs?", 10, "AAPL")} == {"A25"}


def test_a_question_naming_one_company_is_limited_to_it(corpus):
    hits = searcher(corpus)("What does Microsoft say about currency swings?", 10)
    assert {h.cik for h in hits} == {"222"}


def test_a_question_naming_two_companies_gets_passages_from_both(corpus):
    s = searcher(corpus)
    hits = s("Compare Apple and Microsoft on tariffs", 4)
    assert {h.cik for h in hits} == {"111", "222"} and len(hits) == 4
    assert "balanced across AAPL, MSFT" in s.last_scope


def test_an_explicit_ticker_beats_names_in_the_question(corpus):
    hits = searcher(corpus)("Compare Apple and Microsoft on tariffs", 6, "MSFT")
    assert {h.cik for h in hits} == {"222"}


def test_modes_all_return_passages_and_keyword_needs_no_embedding(corpus):
    for mode in ("vector", "keyword", "hybrid"):
        assert searcher(corpus, mode=mode)("tariffs trade disputes component costs", 3), mode
    def boom(_):
        raise AssertionError("keyword search must not embed the question")
    assert searcher(corpus, mode="keyword", embed=boom)("tariffs trade disputes", 3)


def test_unknown_mode_is_rejected(corpus):
    with pytest.raises(ValueError):
        searcher(corpus, mode="semantic")


def test_rerank_returns_k_passages_without_repeating_any(corpus):
    hits = searcher(corpus, rerank=True)("tariffs trade disputes component costs", 3)
    assert len(hits) == 3 and len({h.chunk_id for h in hits}) == 3


# --- expand_hits: widen a chunk toward its whole risk -------------------------------------------

class _Cur:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


class _SpanConn:
    """Answers the one query expand_hits makes: the risk's offsets, by (accession, idx)."""

    def __init__(self, spans):
        self.spans = spans

    def execute(self, sql, params):
        return _Cur(self.spans.get(tuple(params)))


def _chunk_hit(chunk_id, acc, idx, start, end, text, score=1.0):
    return Hit(chunk_id, acc, "1", None, None, None, idx, None, "h", start, end, text, score, "vector")


def _filing(tmp_path, acc="A-1", size=10000):
    text = "".join(f"{i:05d}|" for i in range(size // 6 + 1))[:size]
    folder = tmp_path / "0001" / acc
    folder.mkdir(parents=True)
    (folder / "full.txt").write_text(text, encoding="utf-8")
    return text


def test_a_short_risk_is_widened_to_the_whole_risk_as_an_exact_slice(tmp_path):
    from sec_risk_diff.search import expand_hits

    full = _filing(tmp_path)
    conn = _SpanConn({("A-1", 0): (100, 2100)})
    out = expand_hits(conn, [_chunk_hit(1, "A-1", 0, 900, 1500, full[900:1500])], tmp_path, max_chars=6000)
    assert (out[0].start, out[0].end) == (100, 2100)
    assert out[0].text == full[100:2100]


def test_a_long_risk_gets_a_window_that_contains_the_hit_and_respects_the_limit(tmp_path):
    from sec_risk_diff.search import expand_hits

    full = _filing(tmp_path)
    conn = _SpanConn({("A-1", 0): (0, 9000)})
    for start in (0, 3000, 8000):
        h = _chunk_hit(1, "A-1", 0, start, start + 600, full[start:start + 600])
        w = expand_hits(conn, [h], tmp_path, max_chars=3000)[0]
        assert w.start <= h.start and h.end <= w.end
        assert w.end - w.start <= 3000 and 0 <= w.start and w.end <= 9000
        assert w.text == full[w.start:w.end]


def test_chunks_of_one_risk_collapse_into_the_best_ranked_one(tmp_path):
    from sec_risk_diff.search import expand_hits

    full = _filing(tmp_path)
    conn = _SpanConn({("A-1", 0): (0, 3000), ("A-1", 1): (3000, 4000)})
    hits = [_chunk_hit(1, "A-1", 0, 2000, 2500, "x", 0.9), _chunk_hit(2, "A-1", 1, 3100, 3300, "y", 0.8),
            _chunk_hit(3, "A-1", 0, 0, 500, "z", 0.7)]
    out = expand_hits(conn, hits, tmp_path, max_chars=6000)
    assert [h.chunk_id for h in out] == [1, 2]


def test_a_hit_with_no_risk_row_or_no_file_is_left_alone(tmp_path):
    from sec_risk_diff.search import expand_hits

    h = _chunk_hit(1, "A-1", 0, 5, 9, "abcd")
    assert expand_hits(_SpanConn({}), [h], tmp_path)[0] is h
    assert expand_hits(_SpanConn({("A-1", 0): (0, 100)}), [h], tmp_path)[0] is h


# --- auto mode: the mode follows the shape of the question ---

def test_choose_mode_sends_questions_to_vector_and_statements_or_keywords_to_hybrid():
    from sec_risk_diff.search import choose_mode
    assert choose_mode("What could happen if tariffs rise?") == "vector"
    assert choose_mode("tariffs on imported components?") == "vector"      # a question mark is enough
    assert choose_mode("  how does the company manage currency risk") == "vector"
    assert choose_mode("goodwill impairment charge") == "hybrid"
    assert choose_mode("We incurred approximately $800 million in inventory charges in 2025.") == "hybrid"


def _searcher(mode, embed):
    from sec_risk_diff.search import Searcher
    return Searcher(None, None, "recipe", mode=mode, embed=embed)


def test_auto_falls_back_to_keyword_when_the_embedder_is_unreachable_but_a_fixed_mode_does_not():
    import pytest
    from sec_risk_diff.embed import EmbeddingError

    def down(_):
        raise EmbeddingError("no embedder")

    assert _searcher("auto", down)._query_vector("What are the risks?") == ("keyword", None)
    with pytest.raises(EmbeddingError):
        _searcher("vector", down)._query_vector("What are the risks?")


def test_auto_embeds_the_question_only_when_it_needs_a_vector():
    import numpy as np
    seen = []
    s = _searcher("auto", lambda q: seen.append(q) or np.zeros(3))
    mode, qv = s._query_vector("What are the risks?")
    assert mode == "vector" and qv is not None and seen == ["What are the risks?"]
    assert _searcher("keyword", lambda q: 1 / 0)._query_vector("tariffs") == ("keyword", None)


def test_unknown_subject_finds_only_a_missing_company_that_is_the_subject_of_a_verb():
    from sec_risk_diff.search import unknown_subject
    held = [("1", "AAPL", "Apple Inc."), ("2", "MSFT", "Microsoft Corp")]
    assert unknown_subject("What does Peloton say about its treadmill suppliers?", held) == "Peloton"
    assert unknown_subject("Peloton's 10-K risks?", held) == "Peloton"
    for ok in ("What does Apple say about tariffs?", "What does the Federal Reserve say about rates?",
               "How could GDPR affect the company?", "What does management say about tariffs?",
               "Does Peloton say more than Apple about tariffs?"):  # a held company is named: search runs as usual
        assert unknown_subject(ok, held) is None
