-- Saved chat conversations. Every answer keeps its status, its checked claims and the passages it
-- was written from, so any answer can be audited later.
CREATE TABLE conversations (
    id          BIGSERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    model       TEXT NOT NULL,
    ticker      TEXT
);

CREATE TABLE messages (
    id               BIGSERIAL PRIMARY KEY,
    conversation_id  BIGINT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    turn             INTEGER NOT NULL,
    question         TEXT NOT NULL,   -- what the user typed
    standalone       TEXT NOT NULL,   -- what was searched for
    status           TEXT NOT NULL,   -- answered | partial | unverified | refused | error | smalltalk
    answer           TEXT NOT NULL DEFAULT '',
    claims           JSONB NOT NULL DEFAULT '[]'::jsonb,
    sources          JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (conversation_id, turn)
);
CREATE INDEX messages_conversation ON messages (conversation_id, turn);
