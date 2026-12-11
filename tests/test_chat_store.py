import json

from sec_risk_diff import ask as asking
from sec_risk_diff import chat_store
from sec_risk_diff.chat import Turn
from test_chat import TARIFF, hit


def answered_turn():
    claim = asking.Claim("a claim", 1, TARIFF, True, 1000, 1000 + len(TARIFF), "0000000001-26-000001")
    a = asking.Answer("q?", asking.ANSWERED, "It says so [1]", [claim], [hit(TARIFF, heading="Tariff risk")], "fake")
    return Turn("how about tariffs?", "How could tariffs affect Apple?", a, rewritten=True)


def test_turns_are_saved_and_reloaded_with_claims_and_sources(conn):
    cid = chat_store.start_conversation(conn, "fake", "AAPL")
    chat_store.save_turn(conn, cid, 0, answered_turn())
    chat_store.save_turn(conn, cid, 1, Turn("thanks", "thanks", None, note="You're welcome."))
    t = chat_store.load_transcript(conn, cid)
    assert [m["status"] for m in t] == ["answered", "smalltalk"]
    first = t[0]
    assert first["question"] == "how about tariffs?" and first["standalone"] == "How could tariffs affect Apple?"
    assert first["claims"][0]["verified"] is True and first["claims"][0]["quote"] == TARIFF
    assert first["sources"][0]["heading"] == "Tariff risk" and first["sources"][0]["accession"] == "0000000001-26-000001"
    assert t[1]["answer"] == "You're welcome."


def test_saved_turns_are_visible_to_another_connection(conn, pg_url):
    import psycopg

    cid = chat_store.start_conversation(conn, "fake", None)
    chat_store.save_turn(conn, cid, 0, answered_turn())
    with psycopg.connect(pg_url) as other:
        assert other.execute("SELECT count(*) FROM messages WHERE conversation_id = %s", (cid,)).fetchone()[0] == 1


def test_error_turn_keeps_the_error_text(conn):
    cid = chat_store.start_conversation(conn, "fake", None)
    t = Turn("q?", "q?", asking.Answer("q?", asking.ERROR, error="model timed out", model="fake"))
    chat_store.save_turn(conn, cid, 0, t)
    row = chat_store.load_transcript(conn, cid)[0]
    assert row["status"] == "error" and row["answer"] == "model timed out" and row["claims"] == [] and row["sources"] == []


def test_deleting_a_conversation_removes_its_messages(conn):
    cid = chat_store.start_conversation(conn, "fake", None)
    chat_store.save_turn(conn, cid, 0, answered_turn())
    conn.execute("DELETE FROM conversations WHERE id = %s", (cid,))
    assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 0
