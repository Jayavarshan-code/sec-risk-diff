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
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",  # constrains the reply to valid JSON
            "think": False,  # no hidden reasoning pass; faster, and we only want the JSON
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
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
