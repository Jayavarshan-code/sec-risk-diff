-- sec-risk-diff schema, version 1.
--
-- Files stay the source of truth for bytes (raw HTML, canonical full.txt);
-- this database holds everything structured, linked back to those files by
-- hash and by character offsets into full.txt.

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------- filings

CREATE TABLE companies (
    cik     TEXT PRIMARY KEY,
    ticker  TEXT,
    name    TEXT
);

CREATE TABLE filings (
    accession       TEXT PRIMARY KEY,
    cik             TEXT NOT NULL REFERENCES companies (cik),
    form            TEXT NOT NULL,
    filing_date     DATE,
    report_date     DATE,
    source_url      TEXT,
    raw_sha256      TEXT NOT NULL,
    raw_path        TEXT NOT NULL,
    text_sha256     TEXT,                 -- hash of full.txt that all offsets refer to
    parser_version  TEXT,
    item1a_status   TEXT CHECK (item1a_status IN ('found', 'not_required', 'not_found')),
    item1a_start    INTEGER,
    item1a_end      INTEGER,
    quality_flags   JSONB NOT NULL DEFAULT '[]'::jsonb,
    loaded_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (item1a_start IS NULL OR item1a_end IS NULL OR item1a_start <= item1a_end)
);
CREATE INDEX filings_cik_report_date ON filings (cik, report_date DESC);

-- ------------------------------------------------------------------ risks

CREATE TABLE risks (
    id            BIGSERIAL PRIMARY KEY,
    accession     TEXT NOT NULL REFERENCES filings (accession) ON DELETE CASCADE,
    idx           INTEGER NOT NULL,       -- position within the filing, 0-based
    category      TEXT,
    heading       TEXT NOT NULL,
    body          TEXT NOT NULL,
    start_offset  INTEGER NOT NULL,       -- into full.txt
    end_offset    INTEGER NOT NULL,
    signature     TEXT NOT NULL,
    UNIQUE (accession, idx),
    CHECK (start_offset <= end_offset)
);

-- ----------------------------------------- retrieval: chunks + embeddings

-- A chunk is a span of full.txt: a whole risk when it is short enough,
-- otherwise one piece of a long risk. chunk text is verbatim, so quotes can be
-- verified against it.
CREATE TABLE chunks (
    id            BIGSERIAL PRIMARY KEY,
    accession     TEXT NOT NULL REFERENCES filings (accession) ON DELETE CASCADE,
    risk_id       BIGINT NOT NULL REFERENCES risks (id) ON DELETE CASCADE,
    idx           INTEGER NOT NULL,       -- position within the filing, 0-based
    start_offset  INTEGER NOT NULL,
    end_offset    INTEGER NOT NULL,
    text          TEXT NOT NULL,
    tsv           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (accession, idx),
    CHECK (start_offset < end_offset)
);
CREATE INDEX chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX chunks_risk ON chunks (risk_id);

-- One vector per (chunk, embedder). 768 is nomic-embed-text's dimension;
-- the column is fixed-size so an HNSW index can be built on it. The offline
-- 256-dim hashing baseline stays in the NumPy index and never enters here.
CREATE TABLE embeddings (
    chunk_id   BIGINT NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    embedder   TEXT NOT NULL,
    embedding  vector(768) NOT NULL,
    PRIMARY KEY (chunk_id, embedder)
);
CREATE INDEX embeddings_hnsw ON embeddings USING hnsw (embedding vector_cosine_ops);

-- ------------------------------------------- year-over-year analysis runs

CREATE TABLE analysis_runs (
    id             BIGSERIAL PRIMARY KEY,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    old_accession  TEXT NOT NULL REFERENCES filings (accession),
    new_accession  TEXT NOT NULL REFERENCES filings (accession),
    model          TEXT NOT NULL,
    prompt_sha256  TEXT NOT NULL,
    params         JSONB NOT NULL DEFAULT '{}'::jsonb,
    CHECK (old_accession <> new_accession)
);

CREATE TABLE alignments (
    id           BIGSERIAL PRIMARY KEY,
    run_id       BIGINT NOT NULL REFERENCES analysis_runs (id) ON DELETE CASCADE,
    label        TEXT NOT NULL CHECK (label IN ('unchanged', 'modified', 'new', 'removed')),
    old_risk_id  BIGINT REFERENCES risks (id),
    new_risk_id  BIGINT REFERENCES risks (id),
    score        REAL NOT NULL,
    ratio        REAL NOT NULL,
    -- a pair has both sides; a new risk only a new side; a removed risk only an old side
    CHECK (
        (label IN ('unchanged', 'modified') AND old_risk_id IS NOT NULL AND new_risk_id IS NOT NULL)
        OR (label = 'new' AND old_risk_id IS NULL AND new_risk_id IS NOT NULL)
        OR (label = 'removed' AND old_risk_id IS NOT NULL AND new_risk_id IS NULL)
    )
);
CREATE INDEX alignments_run ON alignments (run_id);

CREATE TABLE findings (
    id            BIGSERIAL PRIMARY KEY,
    alignment_id  BIGINT NOT NULL UNIQUE REFERENCES alignments (id) ON DELETE CASCADE,
    status        TEXT NOT NULL CHECK (status IN ('verified', 'partial', 'unverified', 'error')),
    summary       TEXT NOT NULL DEFAULT '',
    significance  TEXT CHECK (significance IN ('low', 'medium', 'high')),
    error         TEXT NOT NULL DEFAULT ''
);

CREATE TABLE evidence (
    id            BIGSERIAL PRIMARY KEY,
    finding_id    BIGINT NOT NULL REFERENCES findings (id) ON DELETE CASCADE,
    side          TEXT NOT NULL,
    quote         TEXT NOT NULL,
    verified      BOOLEAN NOT NULL,
    start_offset  INTEGER,
    end_offset    INTEGER,
    reason        TEXT NOT NULL DEFAULT '',
    -- a verified quote must say where it is; an unverified one claims no location
    CHECK (verified = (start_offset IS NOT NULL AND end_offset IS NOT NULL))
);
CREATE INDEX evidence_finding ON evidence (finding_id);
