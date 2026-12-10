"""Stage 7b: a small vector index with metadata filtering.

Deliberately simple: an in-memory matrix searched by exact cosine
similarity (brute force). A filing's risk section is a few dozen chunks, so
the whole corpus for hundreds of filings is thousands of vectors, well
inside what numpy scans in milliseconds. A vector database (pgvector,
Qdrant, FAISS) earns its complexity at millions of vectors, concurrent
writers, or approximate-search needs, and none of those apply here.

The index records which embedder produced its vectors and refuses to mix
embedders, because vectors from different models are not comparable.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    metadata: dict


class VectorIndex:
    def __init__(self, embedder_name: str, dim: int | None = None):
        self.embedder_name = embedder_name
        self.dim = dim
        self._ids: list[str] = []
        self._meta: list[dict] = []
        self._matrix = np.zeros((0, dim or 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None:
        if not (len(ids) == len(vectors) == len(metadatas)):
            raise ValueError("ids, vectors and metadatas must be the same length")
        if not ids:
            return
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("vectors must be a list of equal-length lists")
        if self.dim is None:
            self.dim = matrix.shape[1]
            self._matrix = np.zeros((0, self.dim), dtype=np.float32)
        if matrix.shape[1] != self.dim:
            raise ValueError(f"vector dimension {matrix.shape[1]} does not match index dimension {self.dim}")
        duplicates = set(ids) & set(self._ids)
        if duplicates or len(set(ids)) != len(ids):
            raise ValueError(f"duplicate ids: {sorted(duplicates) or 'within the batch'}")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = np.vstack([self._matrix, matrix / norms])
        self._ids.extend(ids)
        self._meta.extend(metadatas)

    def delete_where(self, key: str, value) -> int:
        keep = [i for i, meta in enumerate(self._meta) if meta.get(key) != value]
        removed = len(self._ids) - len(keep)
        if removed:
            self._ids = [self._ids[i] for i in keep]
            self._meta = [self._meta[i] for i in keep]
            self._matrix = self._matrix[keep]
        return removed

    def search(self, query_vector: list[float], k: int = 5, where: dict | None = None) -> list[SearchHit]:
        if not self._ids:
            return []
        query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (self.dim,):
            raise ValueError(f"query dimension {query.shape} does not match index dimension {self.dim}")
        norm = np.linalg.norm(query)
        scores = self._matrix @ (query / (norm if norm else 1.0))
        order = np.argsort(-scores)
        hits = []
        for position in order:
            meta = self._meta[position]
            if where and any(meta.get(key) != value for key, value in where.items()):
                continue
            hits.append(SearchHit(self._ids[position], float(scores[position]), meta))
            if len(hits) == k:
                break
        return hits

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._matrix)
        (directory / "meta.json").write_text(
            json.dumps({"embedder": self.embedder_name, "dim": self.dim, "ids": self._ids, "meta": self._meta}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        index = cls(meta["embedder"], meta["dim"])
        index._ids = meta["ids"]
        index._meta = meta["meta"]
        index._matrix = np.load(directory / "vectors.npy")
        return index

    @classmethod
    def exists(cls, directory: Path) -> bool:
        return (Path(directory) / "meta.json").exists()
