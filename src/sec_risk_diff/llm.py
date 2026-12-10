"""The language-model boundary.

Everything the rest of the code needs from a model is one call: send a system
prompt and a user prompt, get text back. Keeping it this small means the model
can be swapped (or replaced by a scripted fake in tests) without touching the
analysis logic, and nothing else in the project depends on a vendor.

Only a local Ollama backend is provided. There is deliberately no mock model
in the product: a canned model produces plausible-looking "analysis" that is
not analysis. Tests script their own fakes instead.
"""

from __future__ import annotations

import re
import time
from typing import Protocol

import httpx


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class OllamaLLM:
    """A chat model served locally by Ollama. Nothing leaves the machine."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        *,
        num_ctx: int = 16384,
        max_output_tokens: int = 900,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.max_output_tokens = max_output_tokens
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",  # constrains the reply to valid JSON
            "think": False,  # no hidden reasoning pass; faster, and we only want the JSON
            # num_predict caps the reply: a runaway generation would otherwise occupy the
            # model for hours. A reply cut off by the cap is invalid JSON and becomes an
            # explicit error, never a silently truncated answer.
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_output_tokens},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            response = self._client.post(f"{self.base_url}/api/chat", json=body)
        except httpx.ConnectError as exc:
            raise LLMError(f"Could not reach Ollama at {self.base_url}; is it running?") from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama did not answer within the timeout ({exc.__class__.__name__})") from exc
        if response.status_code == 404:
            raise LLMError(f"Ollama has no model '{self.model}'; run `ollama pull {self.model}`")
        if response.status_code != 200:
            raise LLMError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            return response.json()["message"]["content"]
        except (KeyError, ValueError) as exc:
            raise LLMError("Ollama reply had no message content") from exc


class GeminiLLM:
    """Google's hosted Gemini model. The prompt (public filing text) leaves the machine.

    The key is sent in a header, never in the URL, and is never put in an error
    message, so it cannot end up in logs or saved reports.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        max_output_tokens: int = 2048,
        timeout: float = 120.0,
        retries: int = 3,
        retry_wait: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.retries = retries
        self.retry_wait = retry_wait
        if not api_key:
            raise LLMError("No Gemini API key; set GEMINI_API_KEY in .env")
        self.model = model
        self.name = f"gemini:{model}"
        self.base_url = base_url.rstrip("/")
        self.max_output_tokens = max_output_tokens
        self._key = api_key
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, system: str, user: str) -> str:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "application/json",  # constrains the reply to JSON
                "thinkingConfig": {"thinkingBudget": 0},  # no hidden reasoning tokens
            },
        }
        url = f"{self.base_url}/models/{self.model}:generateContent"
        for attempt in range(self.retries + 1):
            try:
                response = self._client.post(url, json=body, headers={"x-goog-api-key": self._key})
            except httpx.TimeoutException as exc:
                raise LLMError(f"Gemini did not answer within the timeout ({exc.__class__.__name__})") from None
            except httpx.HTTPError as exc:
                raise LLMError(f"Could not reach Gemini ({exc.__class__.__name__})") from None
            # 503 = model busy: transient, worth a short wait. Anything else is final.
            if response.status_code != 503 or attempt == self.retries:
                break
            time.sleep(self.retry_wait * (attempt + 1))
        if response.status_code == 429:
            wait = re.search(r"retry in ([0-9hms.]+)", response.text)
            raise LLMError("Gemini rate limit or quota reached (free tier is limited per day)"
                           + (f"; retry in {wait.group(1)}" if wait else ""))
        if response.status_code != 200:
            detail = response.text[:200].replace(self._key, "***")
            raise LLMError(f"Gemini returned HTTP {response.status_code}: {detail}")
        try:
            candidate = response.json()["candidates"][0]
            text = "".join(part.get("text", "") for part in candidate["content"]["parts"])
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise LLMError("Gemini reply had no text (blocked or empty)") from None
        if candidate.get("finishReason") == "MAX_TOKENS":
            raise LLMError("Gemini reply was cut off by the output cap")
        return text
