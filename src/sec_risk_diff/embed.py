"""Stage 7a: turn text into vectors.

Two implementations behind one interface:
- `OllamaEmbedder`: a real semantic embedding model served locally by
  Ollama (e.g. `ollama pull nomic-embed-text`). This is what you want.
- `HashingEmbedder`: a deterministic bag-of-words baseline with no model.
  It measures word overlap, not meaning, so it cannot match a risk
  reworded between two years. It exists so tests and offline runs work with
  no model, and as a baseline to compare a real embedder against.
"""

import hashlib
import re
from typing import Protocol

import httpx

_WORD = re.compile(r"[a-z0-9]+")


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash-{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for word in _WORD.findall(text.lower()):
                digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[bucket] += sign
            vectors.append(vector)
        return vectors


class OllamaEmbedder:
    def __init__(
        self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434", *,
        batch_size: int = 32, timeout: float = 120.0, transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset:offset + self.batch_size]
            try:
                response = self._client.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": batch})
            except httpx.ConnectError as exc:
                raise EmbeddingError(f"Could not reach Ollama at {self.base_url}; is it running?") from exc
            if response.status_code == 404:
                raise EmbeddingError(f"Ollama has no model '{self.model}'; run `ollama pull {self.model}`")
            response.raise_for_status()
            embeddings = response.json()["embeddings"]
            if len(embeddings) != len(batch):
                raise EmbeddingError(f"asked for {len(batch)} embeddings, got {len(embeddings)}")
            vectors.extend(embeddings)
        return vectors
