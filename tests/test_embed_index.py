import json
import math

import httpx
import pytest

from sec_risk_diff.embed import EmbeddingError, HashingEmbedder, OllamaEmbedder
from sec_risk_diff.index import VectorIndex


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_hashing_embedder_is_deterministic_and_reflects_word_overlap():
    embedder = HashingEmbedder()
    cyber_a, cyber_b, currency = embedder.embed([
        "ransomware attack on our systems exposes customer data",
        "a ransomware attack could expose customer data",
        "euro and yen exchange rate fluctuations reduce revenue",
    ])
    assert embedder.embed(["ransomware attack on our systems exposes customer data"])[0] == cyber_a
    assert _cosine(cyber_a, cyber_b) > _cosine(cyber_a, currency)


def _ollama(handler, **kwargs) -> OllamaEmbedder:
    return OllamaEmbedder("test-model", "http://ollama.test", transport=httpx.MockTransport(handler), **kwargs)


def test_ollama_embedder_batches_requests_and_keeps_order():
    batches = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        batches.append(body["input"])
        assert body["model"] == "test-model"
        return httpx.Response(200, json={"embeddings": [[float(len(text)), 1.0] for text in body["input"]]})

    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = _ollama(handler, batch_size=2).embed(texts)
    assert batches == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_ollama_embedder_explains_a_missing_model():
    with pytest.raises(EmbeddingError, match="ollama pull test-model"):
        _ollama(lambda r: httpx.Response(404)).embed(["x"])


def test_ollama_embedder_explains_a_server_that_is_down():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(EmbeddingError, match="is it running"):
        _ollama(handler).embed(["x"])


def test_ollama_embedder_rejects_a_wrong_number_of_embeddings():
    with pytest.raises(EmbeddingError, match="got 1"):
        _ollama(lambda r: httpx.Response(200, json={"embeddings": [[1.0]]})).embed(["a", "b"])


def _index() -> VectorIndex:
    index = VectorIndex("test")
    index.add(
        ["a", "b", "c"],
        [[1, 0], [0, 1], [0.9, 0.1]],
        [{"year": 2023, "topic": "x"}, {"year": 2023, "topic": "y"}, {"year": 2024, "topic": "x"}],
    )
    return index


def test_search_ranks_by_cosine_similarity():
    hits = _index().search([1, 0], k=3)
    assert [h.id for h in hits] == ["a", "c", "b"]
    assert hits[0].score == pytest.approx(1.0)


def test_search_respects_k_and_metadata_filters():
    index = _index()
    assert len(index.search([1, 0], k=1)) == 1
    assert [h.id for h in index.search([1, 0], k=5, where={"year": 2024})] == ["c"]
    assert index.search([1, 0], where={"year": 1999}) == []


def test_delete_where_removes_only_matching_entries():
    index = _index()
    assert index.delete_where("year", 2023) == 2
    assert [h.id for h in index.search([1, 0], k=5)] == ["c"]


def test_duplicate_ids_and_dimension_mismatches_are_rejected():
    index = _index()
    with pytest.raises(ValueError, match="duplicate"):
        index.add(["a"], [[1, 0]], [{}])
    with pytest.raises(ValueError, match="dimension"):
        index.add(["d"], [[1, 0, 0]], [{}])
    with pytest.raises(ValueError, match="dimension"):
        index.search([1, 0, 0])


def test_a_zero_vector_does_not_crash_or_poison_results():
    index = _index()
    index.add(["zero"], [[0, 0]], [{}])
    assert index.search([1, 0], k=1)[0].id == "a"


def test_save_and_load_round_trip(tmp_path):
    index = _index()
    index.save(tmp_path / "idx")
    loaded = VectorIndex.load(tmp_path / "idx")
    assert loaded.embedder_name == "test" and len(loaded) == 3
    assert [h.id for h in loaded.search([1, 0], k=3)] == ["a", "c", "b"]
    assert VectorIndex.exists(tmp_path / "idx") and not VectorIndex.exists(tmp_path / "nope")


def test_embedder_follows_ollama_base_url_so_a_remote_gpu_does_the_embedding(monkeypatch):
    from sec_risk_diff.embed import OllamaEmbedder
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://example-tunnel.trycloudflare.com/")
    assert OllamaEmbedder().base_url == "https://example-tunnel.trycloudflare.com"
    assert OllamaEmbedder(base_url="http://other:1").base_url == "http://other:1"  # explicit still wins
