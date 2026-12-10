import httpx
import pytest

from sec_risk_diff import rag_index, retrieve
from sec_risk_diff.chunk import risk_chunks
from sec_risk_diff.embed import EmbeddingError, HashingEmbedder, OllamaEmbedder

EMB = HashingEmbedder(768)

R0 = "Tariffs and trade disputes can raise component costs and reduce margins for hardware products."
R1 = "A cybersecurity breach could expose customer data and lead to fines and lawsuits."
R2 = "Foreign currency swings may reduce reported revenue from international sales."
LONG = " ".join(f"Sentence number {i} discusses supply chain concentration in Asia." for i in range(80))


class FakeRisk:
    def __init__(self, index, start, end):
        self.index, self.start, self.end = index, start, end


def seed(conn, cik="0000000001", acc="A-1", name="Example Corp", ticker="EXM", texts=(R0, R1, R2), report="2025-12-31"):
    """One filing whose full text is the given risk texts joined by newlines."""
    full, spans = "", []
    for t in texts:
        start = len(full)
        full += t
        spans.append((start, len(full)))
        full += "\n"
    conn.execute("INSERT INTO companies (cik, ticker, name) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING", (cik, ticker, name))
    conn.execute("INSERT INTO filings (accession, cik, form, report_date, raw_sha256, raw_path) VALUES (%s,%s,'10-K',%s,'x','p')", (acc, cik, report))
    for i, (s, e) in enumerate(spans):
        conn.execute(
            "INSERT INTO risks (accession, idx, category, heading, body, start_offset, end_offset, signature) VALUES (%s,%s,'Cat',%s,'',%s,%s,'bold')",
            (acc, i, f"Heading {i}.", s, e),
        )
    conn.commit()
    return full


def index_all(conn, full, acc="A-1", header=False):
    rag_index.build_chunks(conn, acc, full)
    rag_index.embed_missing(conn, EMB, header=header)
    conn.commit()


# ---------------------------------------------------------------- chunking

def test_short_risks_are_one_chunk_each_and_exact_slices():
    full = R0 + "\n" + R1
    risks = [FakeRisk(0, 0, len(R0)), FakeRisk(1, len(R0) + 1, len(full))]
    chunks = risk_chunks(risks, full)
    assert [(c.risk_idx, c.text) for c in chunks] == [(0, R0), (1, R1)]
    assert all(full[c.start:c.end] == c.text for c in chunks)


def test_a_long_risk_is_split_with_exact_offsets_and_nothing_lost():
    full = "xx\n" + LONG
    chunks = risk_chunks([FakeRisk(5, 3, len(full))], full, max_chars=1000, overlap_chars=100)
    assert len(chunks) > 2 and {c.risk_idx for c in chunks} == {5}
    assert all(full[c.start:c.end] == c.text and len(c.text) <= 1000 for c in chunks)
    assert chunks[0].start == 3 and chunks[-1].end == len(full)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:]))  # consecutive pieces overlap


def test_blank_risks_are_skipped():
    assert risk_chunks([FakeRisk(0, 0, 3)], "   ") == []


# ------------------------------------------------------- building / embedding

def test_chunks_are_stored_verbatim_and_rebuilding_changes_nothing(conn):
    full = seed(conn)
    assert rag_index.build_chunks(conn, "A-1", full) == 3
    ids = conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()
    assert rag_index.build_chunks(conn, "A-1", full) == 3
    assert conn.execute("SELECT id FROM chunks ORDER BY id").fetchall() == ids
    rows = conn.execute("SELECT start_offset, end_offset, text FROM chunks ORDER BY idx").fetchall()
    assert all(full[s:e] == t for s, e, t in rows)


def test_embedding_is_incremental_and_keeps_recipes_apart(conn):
    full = seed(conn)
    rag_index.build_chunks(conn, "A-1", full)
    assert rag_index.embed_missing(conn, EMB, header=False) == 3
    assert rag_index.embed_missing(conn, EMB, header=False) == 0  # nothing left to do
    assert rag_index.embed_missing(conn, EMB, header=True) == 3  # a different recipe is separate work
    assert conn.execute("SELECT embedder, count(*) FROM embeddings GROUP BY embedder ORDER BY embedder").fetchall() == [("hash-768", 3), ("hash-768|header", 3)]


def test_changed_chunks_drop_their_old_vectors(conn):
    full = seed(conn)
    index_all(conn, full)
    conn.execute("UPDATE risks SET end_offset = end_offset - 5 WHERE idx = 0")
    conn.commit()
    rag_index.build_chunks(conn, "A-1", full)
    assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 0  # stale vectors are gone, not mismatched


def test_embedder_with_the_wrong_dimension_is_refused(conn):
    full = seed(conn)
    rag_index.build_chunks(conn, "A-1", full)
    with pytest.raises(EmbeddingError, match="768"):
        rag_index.embed_missing(conn, HashingEmbedder(256))


def test_context_header_goes_into_the_embedding_input_but_not_the_stored_text(conn):
    full = seed(conn)
    rag_index.build_chunks(conn, "A-1", full)
    seen = []

    class Spy(HashingEmbedder):
        def embed_documents(self, texts):
            seen.extend(texts)
            return super().embed_documents(texts)

    rag_index.embed_missing(conn, Spy(768), header=True)
    assert seen[0].startswith("Example Corp (EXM) 10-K, fiscal period ending 2025-12-31. Category: Cat. Risk: Heading 0.\n")
    assert seen[0].endswith(R0)
    assert conn.execute("SELECT text FROM chunks ORDER BY idx").fetchone()[0] == R0  # stored text is verbatim


# --------------------------------------------------------------- retrieval

def test_vector_search_ranks_the_most_similar_chunk_first(conn):
    full = seed(conn)
    index_all(conn, full)
    qv = EMB.embed_queries(["cybersecurity breach exposes customer data"])[0]
    hits = retrieve.vector_search(conn, qv, "hash-768", k=3)
    assert hits[0].risk_idx == 1 and hits[0].method == "vector"
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert hits[0].text == R1 and hits[0].company == "Example Corp" and hits[0].report_date == "2025-12-31"


def test_keyword_search_stems_and_accepts_any_word(conn):
    full = seed(conn)
    index_all(conn, full)
    hits = retrieve.keyword_search(conn, "What does the company say about tariff?")
    assert [h.risk_idx for h in hits][0] == 0  # 'tariff' matches 'Tariffs'; filler words don't block it
    assert retrieve.keyword_search(conn, "zzzzqqqq") == []
    assert retrieve.keyword_search(conn, "???") == []
    retrieve.keyword_search(conn, "'; DROP TABLE chunks; --")  # hostile text is just words
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 3  # table still there, rows intact


def test_filters_limit_results_to_a_company_or_a_filing(conn):
    f1 = seed(conn, cik="1", acc="A-1", name="One")
    f2 = seed(conn, cik="2", acc="B-1", name="Two")
    rag_index.build_chunks(conn, "A-1", f1)
    rag_index.build_chunks(conn, "B-1", f2)
    rag_index.embed_missing(conn, EMB, header=False)
    conn.commit()
    qv = EMB.embed_queries(["tariffs"])[0]
    assert {h.cik for h in retrieve.vector_search(conn, qv, "hash-768", k=10)} == {"1", "2"}
    assert {h.cik for h in retrieve.vector_search(conn, qv, "hash-768", k=10, ciks=["2"])} == {"2"}
    assert {h.accession for h in retrieve.keyword_search(conn, "tariffs", k=10, accessions=["A-1"])} == {"A-1"}
    assert retrieve.vector_search(conn, qv, "hash-768", ciks=["nobody"]) == []


def test_search_only_uses_vectors_of_the_requested_recipe(conn):
    full = seed(conn)
    index_all(conn, full, header=False)
    qv = EMB.embed_queries(["tariffs"])[0]
    assert retrieve.vector_search(conn, qv, "hash-768|header") == []


def test_hybrid_surfaces_a_chunk_that_only_one_method_finds(conn):
    # Chunk 'rare' has the exact word but a vector unlike the query; chunk 'near' has the opposite.
    full = seed(conn, texts=("zebra quagga okapi savanna", "alpha beta gamma delta epsilon", "unrelated filler words here"))
    index_all(conn, full)
    query = "alpha beta gamma delta zebra"
    qv = EMB.embed_queries([query])[0]
    vec_top = retrieve.vector_search(conn, qv, "hash-768", k=1)[0].risk_idx
    kw_top = retrieve.keyword_search(conn, query, k=3)
    hybrid = retrieve.hybrid_search(conn, query, qv, "hash-768", k=3)
    assert {h.risk_idx for h in hybrid} >= {vec_top, kw_top[0].risk_idx}
    assert all(h.method == "hybrid" for h in hybrid)
    scores = [h.score for h in hybrid]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_rewards_agreement_between_methods(conn):
    full = seed(conn)
    index_all(conn, full)
    query = "cybersecurity breach customer data fines"
    qv = EMB.embed_queries([query])[0]
    hybrid = retrieve.hybrid_search(conn, query, qv, "hash-768", k=3)
    assert hybrid[0].risk_idx == 1
    assert hybrid[0].score > 1.0 / (retrieve.RRF_K + 1)  # got credit from both lists


def test_or_query_builds_a_safe_tsquery():
    assert retrieve.or_query("Apple's tariffs, 2026!") == "Apple | s | tariffs | 2026"
    assert retrieve.or_query("?!") is None


# ------------------------------------------------------- embedder prefixes

def _ollama(captured, **kw):
    def handler(request):
        import json
        captured.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"embeddings": [[0.0] * 768 for _ in captured[-1]]})
    return OllamaEmbedder(transport=httpx.MockTransport(handler), **kw)


def test_document_and_query_prefixes_are_applied_to_the_right_calls():
    sent = []
    e = _ollama(sent, document_prefix="search_document: ", query_prefix="search_query: ")
    e.embed_documents(["a", "b"])
    e.embed_queries(["q"])
    e.embed(["raw"])
    assert sent == [["search_document: a", "search_document: b"], ["search_query: q"], ["raw"]]


def test_prefixes_change_the_embedder_name_so_vectors_are_never_mixed():
    assert _ollama([]).name == "ollama:nomic-embed-text"
    assert _ollama([], document_prefix="search_document: ", query_prefix="search_query: ").name == "ollama:nomic-embed-text+prefix"


def _h(cid, method="vector"):
    return retrieve.Hit(cid, "A", "1", None, None, None, cid, None, "h", 0, 1, "t", 0.0, method)


def test_fusion_orders_by_rank_not_just_by_appearance():
    # chunk 9 is first in one list; chunk 2 is last in the other. Same number of
    # appearances, so only the ranks can separate them (and chunk 2 has the
    # lower id, so a tie would wrongly put it first).
    fused = retrieve.reciprocal_rank_fusion([[_h(9), _h(5), _h(6), _h(7)], [_h(8), _h(3), _h(4), _h(2)]], k=8)
    order = [h.chunk_id for h in fused]
    assert order.index(9) < order.index(2) and order.index(8) < order.index(2)
    assert fused[0].score == pytest.approx(1 / (retrieve.RRF_K + 1))


def test_fusion_adds_scores_for_chunks_in_both_lists_and_truncates():
    fused = retrieve.reciprocal_rank_fusion([[_h(1), _h(2)], [_h(2), _h(3)]], k=2)
    assert [h.chunk_id for h in fused] == [2, 1]
    assert fused[0].score == pytest.approx(1 / (retrieve.RRF_K + 2) + 1 / (retrieve.RRF_K + 1))
    assert all(h.method == "hybrid" for h in fused)


def test_recipes_parse_into_an_embedder_and_a_header_flag():
    e, header = rag_index.parse_recipe("hash")
    assert (e.name, header) == ("hash-768", False)
    e, header = rag_index.parse_recipe("nomic+prefix+header")
    assert (e.name, header, e.document_prefix, e.query_prefix) == ("ollama:nomic-embed-text+prefix", True, "search_document: ", "search_query: ")
    e, header = rag_index.parse_recipe("nomic")
    assert (e.name, header, e.document_prefix) == ("ollama:nomic-embed-text", False, "")
    assert rag_index.recipe_name(*rag_index.parse_recipe("nomic+header")) == "ollama:nomic-embed-text|header"


@pytest.mark.parametrize("bad", ["gpt", "nomic+prefx", "nomic+header+header", "hash+prefix", ""])
def test_bad_recipes_are_rejected(bad):
    with pytest.raises(ValueError, match="bad recipe"):
        rag_index.parse_recipe(bad)


def _visible_elsewhere(pg_url, sql):
    import psycopg
    with psycopg.connect(pg_url) as other:
        return other.execute(sql).fetchone()[0]


def test_chunks_and_embeddings_are_committed_as_they_are_written(conn, pg_url):
    full = seed(conn)
    rag_index.build_chunks(conn, "A-1", full)  # no commit by the caller
    assert _visible_elsewhere(pg_url, "SELECT count(*) FROM chunks") == 3
    rag_index.embed_missing(conn, EMB, header=False)
    assert _visible_elsewhere(pg_url, "SELECT count(*) FROM embeddings") == 3


def test_a_loaded_filing_is_committed_without_the_caller_committing(conn, pg_url, tmp_path):
    from test_load import make_filing
    from sec_risk_diff import load
    raw, proc = make_filing(tmp_path)
    load.load_all(conn, proc, raw)
    assert _visible_elsewhere(pg_url, "SELECT count(*) FROM risks") == 2
