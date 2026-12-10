import json

import httpx
import pytest

from sec_risk_diff.llm import GeminiLLM, LLMError

KEY = "SECRET-KEY-123"


def _llm(handler, **kw):
    return GeminiLLM("gemini-test", KEY, transport=httpx.MockTransport(handler), **kw)


def _ok(text, finish="STOP"):
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}]}


def test_returns_text_and_sends_key_in_header_not_url():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_ok('{"a": 1}'))

    assert _llm(handler).complete("sys", "usr") == '{"a": 1}'
    assert seen["key"] == KEY and KEY not in seen["url"]
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert seen["body"]["generationConfig"]["temperature"] == 0
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"


def test_no_key_is_refused():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM("m", None)


def test_http_error_never_contains_the_key():
    def handler(request):
        return httpx.Response(400, text=f"bad key {KEY} supplied")

    with pytest.raises(LLMError) as exc:
        _llm(handler).complete("s", "u")
    assert KEY not in str(exc.value) and "400" in str(exc.value)


def test_rate_limit_is_explicit():
    with pytest.raises(LLMError, match="rate limit"):
        _llm(lambda r: httpx.Response(429, text="x")).complete("s", "u")


def test_truncated_reply_is_an_error_not_partial_text():
    with pytest.raises(LLMError, match="cut off"):
        _llm(lambda r: httpx.Response(200, json=_ok('{"summ', finish="MAX_TOKENS"))).complete("s", "u")


def test_blocked_or_empty_reply_is_an_error():
    with pytest.raises(LLMError, match="no text"):
        _llm(lambda r: httpx.Response(200, json={"candidates": []})).complete("s", "u")


def test_network_failure_hides_details_and_key():
    def handler(request):
        raise httpx.ConnectError(f"boom {KEY}")

    with pytest.raises(LLMError) as exc:
        _llm(handler).complete("s", "u")
    assert KEY not in str(exc.value)


def test_busy_503_is_retried_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="busy") if len(calls) < 3 else httpx.Response(200, json=_ok("{}"))

    assert _llm(handler, retry_wait=0).complete("s", "u") == "{}"
    assert len(calls) == 3


def test_persistent_503_gives_up_with_an_error():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="busy")

    with pytest.raises(LLMError, match="503"):
        _llm(handler, retries=2, retry_wait=0).complete("s", "u")
    assert len(calls) == 3


def test_other_errors_are_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, text="no")

    with pytest.raises(LLMError):
        _llm(handler, retry_wait=0).complete("s", "u")
    assert len(calls) == 1


def test_ollama_base_url_defaults_to_local_and_reads_override(monkeypatch):
    from sec_risk_diff import config

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    assert config.ollama_base_url(None) == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://x.trycloudflare.com")
    assert config.ollama_base_url(None) == "https://x.trycloudflare.com"


def test_colab_notebook_is_valid_json_with_code_cells():
    import pathlib

    nb = json.loads((pathlib.Path(__file__).parents[1] / "colab" / "ollama_server.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert any("\"serve\"" in c for c in code) and any("OLLAMA_BASE_URL" in c for c in code)
    for c in code:  # every non-magic cell must at least be valid Python
        if not any(line.lstrip().startswith(("!", "%")) for line in c.splitlines()):
            compile(c, "cell", "exec")
