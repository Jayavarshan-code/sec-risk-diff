"""Save and reload chat conversations (tables from migration 003)."""

from __future__ import annotations

import json
from dataclasses import asdict

import psycopg

from .chat import Turn


def start_conversation(conn: psycopg.Connection, model: str, ticker: str | None) -> int:
    cid = conn.execute("INSERT INTO conversations (model, ticker) VALUES (%s, %s) RETURNING id", (model, ticker)).fetchone()[0]
    conn.commit()
    return cid


def save_turn(conn: psycopg.Connection, conversation_id: int, index: int, turn: Turn) -> None:
    a = turn.answer
    status, answer = ("smalltalk", turn.note) if a is None else (a.status, a.answer or a.error)
    claims = [asdict(c) for c in a.claims] if a else []
    sources = [{"accession": h.accession, "ticker": h.ticker, "report_date": h.report_date, "heading": h.heading,
                "start": h.start, "end": h.end} for h in a.sources] if a else []
    conn.execute(
        "INSERT INTO messages (conversation_id, turn, question, standalone, status, answer, claims, sources)"
        " VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)",
        (conversation_id, index, turn.question, turn.standalone, status, answer, json.dumps(claims), json.dumps(sources)),
    )
    conn.commit()


def load_transcript(conn: psycopg.Connection, conversation_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT turn, question, standalone, status, answer, claims, sources FROM messages"
        " WHERE conversation_id = %s ORDER BY turn", (conversation_id,)).fetchall()
    return [dict(zip(("turn", "question", "standalone", "status", "answer", "claims", "sources"), r)) for r in rows]
