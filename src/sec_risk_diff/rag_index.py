"""Turn loaded risks into searchable chunks and vectors, inside Postgres.

Two steps, each safe to repeat:

1. ``build_chunks`` cuts a filing's risks into chunks (whole risks where they
   fit) and stores them. If the chunks would be identical to what is already
   stored, nothing changes and existing embeddings are kept.
2. ``embed_missing`` embeds every chunk that has no vector yet for a given
   *recipe* and stores it.

A recipe is everything that changes what a vector means: the embedding model,
whether task prefixes were used, and whether a context header (company, period,
category, risk heading) was put in front of the chunk text before embedding.
Vectors from different recipes live side by side and are never mixed. The
stored chunk text is always the verbatim filing text; the header only exists
inside the embedding input.
"""

from __future__ import annotations

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .chunk import risk_chunks
from .embed import EmbeddingError, HashingEmbedder, OllamaEmbedder

EMBEDDING_DIM = 768  # fixed by the embeddings.embedding column


class _Risk:
    """Just the fields risk_chunks reads."""

    def __init__(self, index: int, start: int, end: int):
        self.index, self.start, self.end = index, start, end


def parse_recipe(spec: str):
    """'nomic+prefix+header' -> (embedder, header). The first word picks the model
    ('nomic' or 'hash'); '+prefix' adds the task prefixes nomic was trained with;
    '+header' puts the context header in front of each chunk before embedding."""
    model, *options = spec.split("+")
    unknown = set(options) - {"prefix", "header"}
    if model not in ("nomic", "hash") or unknown or len(options) != len(set(options)):
        raise ValueError(f"bad recipe '{spec}': use nomic or hash, plus optional +prefix and +header")
    if model == "hash":
        if "prefix" in options:
            raise ValueError(f"bad recipe '{spec}': the hash baseline has no prefixes")
        embedder = HashingEmbedder(EMBEDDING_DIM)
    elif "prefix" in options:
        embedder = OllamaEmbedder(document_prefix="search_document: ", query_prefix="search_query: ")
    else:
        embedder = OllamaEmbedder()
    return embedder, "header" in options


def recipe_name(embedder, header: bool) -> str:
    return embedder.name + ("|header" if header else "")


def context_header(name: str | None, ticker: str | None, report_date, category: str | None, heading: str) -> str:
    who = name or "Unknown company"
    if ticker:
        who += f" ({ticker})"
    period = f"fiscal period ending {report_date}" if report_date else "fiscal period unknown"
    parts = [f"{who} 10-K, {period}."]
    if category:
        parts.append(f"Category: {category}.")
    parts.append(f"Risk: {heading}")
    return " ".join(parts)


def build_chunks(
    conn: psycopg.Connection, accession: str, full_text: str, *, max_chars: int = 2400, overlap_chars: int = 200
) -> int:
    """Store the filing's chunks. Returns how many chunks the filing now has."""
    rows = conn.execute(
        "SELECT id, idx, start_offset, end_offset FROM risks WHERE accession = %s ORDER BY idx", (accession,)
    ).fetchall()
    risk_id = {idx: rid for rid, idx, _, _ in rows}
    chunks = risk_chunks([_Risk(idx, s, e) for _, idx, s, e in rows], full_text, max_chars=max_chars, overlap_chars=overlap_chars)
    wanted = [(c.risk_idx, c.start, c.end) for c in chunks]

    stored = conn.execute(
        "SELECT r.idx, c.start_offset, c.end_offset FROM chunks c JOIN risks r ON r.id = c.risk_id"
        " WHERE c.accession = %s ORDER BY c.idx", (accession,),
    ).fetchall()
    if stored == wanted:
        return len(chunks)
    conn.commit()  # end the reads' transaction so the replacement below is one real, committed transaction
    with conn.transaction():
        conn.execute("DELETE FROM chunks WHERE accession = %s", (accession,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (accession, risk_id, idx, start_offset, end_offset, text) VALUES (%s,%s,%s,%s,%s,%s)",
                [(accession, risk_id[c.risk_idx], i, c.start, c.end, c.text) for i, c in enumerate(chunks)],
            )
    return len(chunks)


def _pending(conn: psycopg.Connection, recipe: str, accessions: list[str] | None):
    return conn.execute(
        "SELECT c.id, c.text, co.name, co.ticker, f.report_date, r.category, r.heading"
        " FROM chunks c JOIN risks r ON r.id = c.risk_id JOIN filings f ON f.accession = c.accession"
        " JOIN companies co ON co.cik = f.cik"
        " WHERE NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.chunk_id = c.id AND e.embedder = %s)"
        "   AND (%s::text[] IS NULL OR c.accession = ANY(%s))"
        " ORDER BY c.id",
        (recipe, accessions, accessions),
    ).fetchall()


def embed_missing(
    conn: psycopg.Connection, embedder, *, header: bool = True, accessions: list[str] | None = None, batch_size: int = 16
) -> int:
    """Embed chunks that have no vector for this recipe. Returns how many were embedded."""
    register_vector(conn)
    recipe = recipe_name(embedder, header)
    todo = _pending(conn, recipe, accessions)
    conn.commit()  # end the read's transaction: each batch below then commits on its own, so progress survives a crash
    done = 0
    for offset in range(0, len(todo), batch_size):
        batch = todo[offset:offset + batch_size]
        texts = [
            (context_header(name, ticker, report_date, category, heading) + "\n" + text) if header else text
            for _, text, name, ticker, report_date, category, heading in batch
        ]
        vectors = embedder.embed_documents(texts)
        if any(len(v) != EMBEDDING_DIM for v in vectors):
            raise EmbeddingError(
                f"embedder '{embedder.name}' returned {len(vectors[0])}-dimension vectors; "
                f"the database column holds {EMBEDDING_DIM}"
            )
        with conn.transaction():
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO embeddings (chunk_id, embedder, embedding) VALUES (%s, %s, %s)",
                    [(row[0], recipe, np.asarray(v, dtype=np.float32)) for row, v in zip(batch, vectors)],
                )
        done += len(batch)
    return done
