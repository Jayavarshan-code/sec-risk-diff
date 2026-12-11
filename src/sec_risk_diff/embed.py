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

from sec_risk_diff import config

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

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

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
    """`document_prefix` / `query_prefix`: some retrieval models (the nomic family)
    are trained with a task prefix on stored text and on questions, e.g.
    "search_document: " and "search_query: ". They change the vectors, so they
    are part of the embedder's name: vectors made with different prefixes must
    never be compared."""

    def __init__(
        self, model: str = "nomic-embed-text", base_url: str | None = None, *,
        document_prefix: str = "", query_prefix: str = "",
        batch_size: int = 32, timeout: float = 120.0, transport: httpx.BaseTransport | None = None,
        cpu_only: bool | None = None,
    ):
        self.model = model
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.name = f"ollama:{model}" + ("+prefix" if document_prefix or query_prefix else "")
        self.base_url = (base_url or config.ollama_base_url()).rstrip("/")  # OLLAMA_BASE_URL sends it to a remote GPU
        self.batch_size = batch_size
        self.cpu_only = config.ollama_embed_cpu() if cpu_only is None else cpu_only
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed([self.document_prefix + t for t in texts])

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self.embed([self.query_prefix + t for t in texts])

    def _body(self, batch: list[str]) -> dict:
        body: dict = {"model": self.model, "input": batch}
        if self.cpu_only:
            body["options"] = {"num_gpu": 0}  # zero layers on the GPU: the model runs on the CPU
        return body

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset:offset + self.batch_size]
            try:
                response = self._client.post(f"{self.base_url}/api/embed", json=self._body(batch))
            except httpx.ConnectError as exc:
                raise EmbeddingError(f"Could not reach Ollama at {self.base_url}; is it running?") from exc
            if response.status_code == 404:
                raise EmbeddingError(
                    f"Ollama at {self.base_url} answered 404 for model '{self.model}'. Either the model is not installed "
                    f"(run `ollama pull {self.model}`) or {self.base_url} is not your Ollama server any more "
                    "(a tunnel such as ngrok that has expired also gives 404)")
            response.raise_for_status()
            embeddings = response.json()["embeddings"]
            if len(embeddings) != len(batch):
                raise EmbeddingError(f"asked for {len(batch)} embeddings, got {len(embeddings)}")
            vectors.extend(embeddings)
        return vectors
