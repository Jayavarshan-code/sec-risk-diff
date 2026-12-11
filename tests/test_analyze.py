import json

import httpx
import pytest

from sec_risk_diff.align import MODIFIED, NEW, REMOVED, UNCHANGED, Match
from sec_risk_diff.analyze import (
    ERROR, PARTIAL, UNVERIFIED, VERIFIED, analyze, analyze_match, build_prompt, changed_passages,
)
from sec_risk_diff.llm import LLMError, OllamaLLM
from sec_risk_diff.segment import Risk

OLD_SENT = "The Company orders components typically for periods up to 150 days ahead of demand."
NEW_SENT = "The Company orders components well ahead of demand and may face cancellation charges."
SHARED = "Component shortages could delay product shipments and raise costs for the Company."

OLD_FILING = "Intro.\nHeading old.\n" + OLD_SENT + " " + SHARED + "\nTail."
NEW_FILING = "Preface text here.\nHeading new.\n" + NEW_SENT + " " + SHARED + "\nEnd."


def risk(text_filing, marker, index=0, heading="Heading"):
    s = text_filing.index(marker)
    e = text_filing.index("\n", s)
    return Risk(index=index, category=None, heading=heading, body="", start=s, end=e, signature="bold")


OLD_R = risk(OLD_FILING, OLD_SENT)
NEW_R = risk(NEW_FILING, NEW_SENT)
MOD = Match(MODIFIED, OLD_R, NEW_R, 0.9, 0.8)


class Scripted:
    """A fake model that returns a fixed reply and records what it was asked."""

    name = "scripted"

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def good(**over):
    base = {
        "summary": "Apple no longer states the 150 day ordering horizon.",
        "significance": "low",
        "evidence": [
            {"side": "old", "quote": OLD_SENT},
            {"side": "new", "quote": NEW_SENT},
        ],
    }
    base.update(over)
    return base


def run(match, reply):
    return analyze_match(match, old_filing_text=OLD_FILING, new_filing_text=NEW_FILING, llm=Scripted(reply), program_pick=False)


def test_real_quotes_give_a_verified_finding_with_exact_spans():
    f = run(MOD, good())
    assert f.status == VERIFIED and f.model == "scripted" and f.significance == "low"
    old_ev, new_ev = f.evidence
    assert OLD_FILING[old_ev.start:old_ev.end] == OLD_SENT
    assert NEW_FILING[new_ev.start:new_ev.end] == NEW_SENT


def test_an_invented_quote_is_caught():
    reply = good(evidence=[{"side": "new", "quote": "The Company will stop selling hardware entirely next year."}])
    f = run(MOD, reply)
    assert f.status == UNVERIFIED and not f.evidence[0].verified and f.summary  # kept, but flagged


def test_one_good_one_bad_quote_is_partial():
    reply = good(evidence=[{"side": "new", "quote": NEW_SENT}, {"side": "old", "quote": "A sentence the old report never contained at all."}])
    assert run(MOD, reply).status == PARTIAL


def test_a_real_sentence_attributed_to_the_wrong_side_is_caught():
    reply = good(evidence=[{"side": "old", "quote": NEW_SENT}])  # exists, but only in the new report
    f = run(MOD, reply)
    assert f.status == UNVERIFIED


def test_no_evidence_is_not_verified():
    assert run(MOD, good(evidence=[])).status == UNVERIFIED


def test_new_risk_may_only_quote_new_text():
    m = Match(NEW, None, NEW_R, 0.0, 0.0)
    assert run(m, good(evidence=[{"side": "new", "quote": NEW_SENT}])).status == VERIFIED
    bad = run(m, good(evidence=[{"side": "old", "quote": OLD_SENT}]))
    assert bad.status == UNVERIFIED and "no 'old' text" in bad.evidence[0].reason


def test_removed_risk_may_only_quote_old_text():
    m = Match(REMOVED, OLD_R, None, 0.0, 0.0)
    assert run(m, good(evidence=[{"side": "old", "quote": OLD_SENT}])).status == VERIFIED
    assert run(m, good(evidence=[{"side": "new", "quote": NEW_SENT}])).status == UNVERIFIED


def test_unchanged_risks_are_never_sent_to_the_model():
    llm = Scripted(good())
    matches = [Match(UNCHANGED, OLD_R, NEW_R, 1.0, 1.0), MOD]
    findings = analyze(matches, old_filing_text=OLD_FILING, new_filing_text=NEW_FILING, llm=llm)
    assert len(llm.calls) == 1 and [f.label for f in findings] == [MODIFIED]
    with pytest.raises(ValueError):
        analyze_match(matches[0], old_filing_text=OLD_FILING, new_filing_text=NEW_FILING, llm=llm)


def test_limit_caps_the_number_of_model_calls():
    llm = Scripted(good())
    analyze([MOD, MOD, MOD], old_filing_text=OLD_FILING, new_filing_text=NEW_FILING, llm=llm, limit=2)
    assert len(llm.calls) == 2


@pytest.mark.parametrize("reply", ["not json at all", "[1, 2]", '{"significance": "low", "evidence": []}', '{"summary": "  ", "evidence": []}', '{"summary": "x", "evidence": "nope"}'])
def test_unusable_replies_become_error_findings_not_crashes(reply):
    f = run(MOD, reply)
    assert f.status == ERROR and "unusable model reply" in f.error


def test_model_failure_becomes_an_error_finding():
    f = run(MOD, LLMError("Could not reach Ollama"))
    assert f.status == ERROR and "Ollama" in f.error and f.model == "scripted"


def test_fenced_json_is_accepted():
    f = run(MOD, "```json\n" + json.dumps(good()) + "\n```")
    assert f.status == VERIFIED


def test_malformed_evidence_items_are_flagged_not_fatal():
    reply = good(evidence=[{"side": "new", "quote": NEW_SENT}, "just a string", {"side": "sideways", "quote": NEW_SENT}])
    f = run(MOD, reply)
    assert f.status == PARTIAL and [e.verified for e in f.evidence] == [True, False, False]


def test_significance_is_normalised_or_dropped():
    assert run(MOD, good(significance=" HIGH ")).significance == "high"
    assert run(MOD, good(significance="critical")).significance is None


def test_prompt_contains_the_edits_and_only_the_relevant_sides():
    p = build_prompt(MOD, "alpha beta gamma delta", "alpha beta zeta delta")
    assert 'replaced "gamma" with "zeta"' in p and "OLD REPORT TEXT" in p and "NEW REPORT TEXT" in p
    only_new = build_prompt(Match(NEW, None, NEW_R, 0, 0), "", "new text")
    assert "NEW REPORT TEXT" in only_new and "OLD REPORT TEXT" not in only_new
    only_old = build_prompt(Match(REMOVED, OLD_R, None, 0, 0), "old text", "")
    assert "OLD REPORT TEXT" in only_old and "NEW REPORT TEXT" not in only_old


def test_changed_passages_finds_insertions_deletions_and_replacements():
    spans = changed_passages("a b c d e", "a x c e f")
    assert ("b", "x") in spans and ("d", "") in spans and ("", "f") in spans


def test_system_prompt_tells_the_model_to_use_ids_and_never_to_quote():
    from sec_risk_diff.analyze import SYSTEM_PROMPT
    assert "Use only the ids you are given" in SYSTEM_PROMPT and "Copy nothing" in SYSTEM_PROMPT


def _ollama(handler):
    return OllamaLLM("m", transport=httpx.MockTransport(handler))


def test_ollama_sends_a_deterministic_json_chat_request_and_returns_the_content():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        return httpx.Response(200, json={"message": {"content": '{"ok": 1}'}})

    out = _ollama(handler).complete("sys", "usr")
    b = seen["body"]
    assert out == '{"ok": 1}' and seen["path"] == "/api/chat"
    assert b["format"] == "json" and b["options"]["temperature"] == 0 and b["stream"] is False and b["think"] is False
    assert [m["role"] for m in b["messages"]] == ["system", "user"]


def test_ollama_errors_are_explained():
    with pytest.raises(LLMError, match="ollama pull m"):
        _ollama(lambda r: httpx.Response(404)).complete("s", "u")
    with pytest.raises(LLMError, match="HTTP 500"):
        _ollama(lambda r: httpx.Response(500, text="boom")).complete("s", "u")
    with pytest.raises(LLMError, match="no message content"):
        _ollama(lambda r: httpx.Response(200, json={})).complete("s", "u")

    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="is it running"):
        _ollama(refuse).complete("s", "u")


def test_a_real_sentence_from_a_different_risk_is_not_evidence():
    other = "Unrelated risk about currency swings could reduce reported revenue materially."
    old_filing = OLD_FILING + "\n" + other
    new_filing = NEW_FILING + "\n" + other
    f = analyze_match(
        MOD, old_filing_text=old_filing, new_filing_text=new_filing,
        llm=Scripted(good(evidence=[{"side": "new", "quote": other}])),
    )
    assert other in new_filing and f.status == UNVERIFIED


def test_progress_callback_fires_after_every_risk_with_running_totals():
    seen = []
    findings = analyze([MOD, MOD, MOD], old_filing_text=OLD_FILING, new_filing_text=NEW_FILING, llm=Scripted(good()),
                       on_finding=lambda f, done, total: seen.append((f.status, done, total)))
    assert seen == [(VERIFIED, 1, 3), (VERIFIED, 2, 3), (VERIFIED, 3, 3)] and len(findings) == 3


def test_a_failure_part_way_does_not_lose_earlier_findings_in_the_callback():
    class Flaky(Scripted):
        def complete(self, system, user):
            self.calls.append(1)
            if len(self.calls) == 2:
                raise LLMError("stalled")
            return json.dumps(good())

    kept = []
    analyze([MOD, MOD, MOD], old_filing_text=OLD_FILING, new_filing_text=NEW_FILING, llm=Flaky(None),
            on_finding=lambda f, d, t: kept.append(f.status))
    assert kept == [VERIFIED, ERROR, VERIFIED]  # the error is one finding, not the end of the run


def test_ollama_caps_how_much_the_model_may_generate():
    seen = {}

    def handler(request):
        seen["options"] = json.loads(request.content)["options"]
        return httpx.Response(200, json={"message": {"content": "{}"}})

    _ollama(handler).complete("s", "u")
    assert seen["options"]["num_predict"] == 900
    OllamaLLM("m", max_output_tokens=123, transport=httpx.MockTransport(handler)).complete("s", "u")
    assert seen["options"]["num_predict"] == 123
