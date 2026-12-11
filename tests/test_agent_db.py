"""The database toolbox and the agent on a real (throwaway) Postgres. Skipped when none is reachable."""

import json

from sec_risk_diff import ask as asking, rag_index, search
from sec_risk_diff.agent.graph import Agent
from sec_risk_diff.agent.tools import DbToolbox, MAX_PASSAGE_CHARS, summary_text
from tests.test_rag import EMB, R0, R1, R2, index_all, seed

R0_NEW = R0 + " Higher tariffs on imports from Asia have already raised our costs in two product lines."
R3 = "Changes in accounting standards could alter how we report revenue and operating expenses."


def two_years(conn, tmp_path):
    """Old filing (R0, R1, R2) and new filing (R0 extended, R1, R3): R0 modified, R1 unchanged, R2 removed, R3 new."""
    fulls = {}
    for acc, texts, date in (("A-1", (R0, R1, R2), "2025-12-31"), ("A-2", (R0_NEW, R1, R3), "2026-12-31")):
        full = seed(conn, acc=acc, texts=texts, report=date)
        conn.execute("UPDATE risks SET body = substring(%s from start_offset + 1 for end_offset - start_offset) WHERE accession = %s", (full, acc))
        conn.commit()
        index_all(conn, full, acc=acc)
        folder = tmp_path / "0000000001" / acc
        folder.mkdir(parents=True)
        (folder / "full.txt").write_text(full, encoding="utf-8")
        fulls[acc] = full
    return fulls


def toolbox(conn, tmp_path):
    return DbToolbox(conn, search.Searcher(conn, EMB, rag_index.recipe_name(EMB, False)), tmp_path)


def test_companies_and_filings_are_listed_from_the_database(conn, tmp_path):
    two_years(conn, tmp_path)
    box = toolbox(conn, tmp_path)
    assert box.companies() == [("0000000001", "EXM", "Example Corp")]
    filings = box.list_filings()
    assert [(f.accession, f.risks) for f in filings] == [("A-1", 3), ("A-2", 3)]
    assert box.list_filings("0000000009") == []


def test_compare_years_aligns_the_two_latest_filings_by_code(conn, tmp_path):
    two_years(conn, tmp_path)
    change = toolbox(conn, tmp_path).compare_years("0000000001")
    assert (change.old_accession, change.new_accession) == ("A-1", "A-2")
    assert change.counts == {"unchanged": 1, "modified": 1, "new": 1, "removed": 1}
    by_label = {i.label: i for i in change.items}
    assert by_label["new"].new_index == 2 and by_label["removed"].old_index == 2 and by_label["modified"].new_index == 0
    assert "1 modified, 1 unchanged, 1 new, 1 removed" in summary_text(change)


def test_compare_years_needs_two_filings_with_risks(conn, tmp_path):
    seed(conn, acc="ONLY")
    assert toolbox(conn, tmp_path).compare_years("0000000001") is None


def test_risk_hit_is_an_exact_slice_of_the_filing(conn, tmp_path):
    fulls = two_years(conn, tmp_path)
    h = toolbox(conn, tmp_path).risk_hit("A-2", 0)
    assert h.text == R0_NEW and fulls["A-2"][h.start:h.end] == h.text and h.company == "Example Corp" and h.report_date == "2026-12-31"
    assert toolbox(conn, tmp_path).risk_hit("A-2", 99) is None
    assert toolbox(conn, tmp_path).risk_hit("NOPE", 0) is None


def test_risk_hit_without_the_processed_text_is_none(conn, tmp_path):
    seed(conn, acc="A-9")
    assert toolbox(conn, tmp_path).risk_hit("A-9", 0) is None


def test_a_long_risk_is_cut_to_the_prompt_limit(conn, tmp_path):
    full = seed(conn, acc="LONG", texts=("word " * 2000,))
    folder = tmp_path / "0000000001" / "LONG"
    folder.mkdir(parents=True)
    (folder / "full.txt").write_text(full, encoding="utf-8")
    assert len(toolbox(conn, tmp_path).risk_hit("LONG", 0).text) == MAX_PASSAGE_CHARS


def test_search_in_stays_inside_the_given_filings(conn, tmp_path):
    two_years(conn, tmp_path)
    box = toolbox(conn, tmp_path)
    hits = box.search_in("tariffs", 5, ["A-1"])
    assert hits and {h.accession for h in hits} == {"A-1"}


class Model:
    name = "fake"

    def __init__(self, quote):
        self.quote, self.calls = quote, []

    def complete(self, system, user):
        self.calls.append(user)
        return json.dumps({"answerable": True, "answer": "Tariff language grew [1]", "claims": [{"text": "more detail on tariffs", "passage": 1, "quote": self.quote}]})


def test_the_agent_answers_what_changed_end_to_end(conn, tmp_path):
    two_years(conn, tmp_path)
    model = Model("Higher tariffs on imports from Asia have already raised our costs in two product lines.")
    out = Agent(toolbox(conn, tmp_path), model).run("What changed in Example Corp's risks this year? Tell me about tariffs.")
    a = out.answer
    assert a.intent == "compare_years" and a.status == asking.ANSWERED
    claim = a.claims[0]
    assert claim.verified and claim.accession == "A-2"
    full = (tmp_path / "0000000001" / "A-2" / "full.txt").read_text(encoding="utf-8")
    assert full[claim.start:claim.end] == claim.quote  # the offsets point at the quote in the real filing text
    assert "1 modified, 1 unchanged, 1 new, 1 removed" in model.calls[0]


def test_the_agent_lists_filings_and_looks_things_up_over_real_search(conn, tmp_path):
    two_years(conn, tmp_path)
    agent = Agent(toolbox(conn, tmp_path), Model(R1))
    listing = agent.run("Which filings do you have?").answer
    assert "1 companies, 2 filings" in listing.answer and "EXM" in listing.answer
    looked_up = agent.run("What does Example Corp say about cybersecurity breaches?").answer
    assert looked_up.intent == "lookup" and looked_up.status == asking.ANSWERED


def long_risk(tag, extra=""):
    return " ".join(f"Sentence {i} of the {tag} risk describes a distinct supply chain concern in some detail." for i in range(45)) + extra


def test_changed_passages_cut_both_years_around_a_deep_change(conn, tmp_path):
    old_text = long_risk("alpha")
    new_text = old_text.replace("Sentence 40 of", "Sentence 40 now also covers new export controls and of")
    fulls = {}
    for acc, text, date in (("L-1", old_text, "2025-12-31"), ("L-2", new_text, "2026-12-31")):
        fulls[acc] = seed(conn, acc=acc, texts=(text,), report=date)
        folder = tmp_path / "0000000001" / acc
        folder.mkdir(parents=True)
        (folder / "full.txt").write_text(fulls[acc], encoding="utf-8")
    new_hit, old_hit = toolbox(conn, tmp_path).changed_passages("L-1", 0, "L-2", 0, 1500)
    assert "new export controls" in new_hit.text and "new export controls" not in old_hit.text and "Sentence 40" in old_hit.text
    assert len(new_hit.text) <= 1500 and len(new_hit.text) < len(new_text) // 2
    assert fulls["L-2"][new_hit.start:new_hit.end] == new_hit.text and fulls["L-1"][old_hit.start:old_hit.end] == old_hit.text
    assert (new_hit.accession, old_hit.accession) == ("L-2", "L-1") and new_hit.report_date == "2026-12-31"
    assert toolbox(conn, tmp_path).changed_passages("L-1", 0, "L-2", 99, 1500) == []


def test_the_agent_quotes_the_changed_sentence_from_deep_inside_a_long_risk(conn, tmp_path):
    old_text = long_risk("alpha")
    new_text = old_text.replace("Sentence 40 of", "Sentence 40 now also covers new export controls and of")
    for acc, text, date in (("L-1", old_text, "2025-12-31"), ("L-2", new_text, "2026-12-31")):
        full = seed(conn, acc=acc, texts=(text,), report=date)
        conn.execute("UPDATE risks SET body = substring(%s from start_offset + 1 for end_offset - start_offset) WHERE accession = %s", (full, acc))
        conn.commit()
        index_all(conn, full, acc=acc)
        folder = tmp_path / "0000000001" / acc
        folder.mkdir(parents=True)
        (folder / "full.txt").write_text(full, encoding="utf-8")
    quote = "Sentence 40 now also covers new export controls and of the alpha risk describes a distinct supply chain concern in some detail."
    model = Model(quote)
    out = Agent(toolbox(conn, tmp_path), model).run("What changed in Example Corp's risks this year?")
    assert out.answer.status == asking.ANSWERED and out.answer.claims[0].verified
    assert "new export controls" in model.calls[0]  # the change reached the model although it is far past the first 2,500 characters
