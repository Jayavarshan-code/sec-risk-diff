from sec_risk_diff import synth_questions as sq


def row(cik, acc, idx, heading, body, newest=True):
    return {"cik": cik, "accession": acc, "idx": idx, "heading": heading, "body": body, "newest": newest}


S1 = "Our suppliers may fail to deliver components on time which could delay product launches and reduce revenue in several markets."
S2 = "Currency swings could change reported earnings materially because many of our sales are priced in several foreign currencies worldwide."


def test_sentences_have_a_useful_length_and_keep_their_offset():
    body = "Short one. " + S1 + " " + S2
    found = sq.candidate_sentences(body)
    assert [s for _, s in found] == [S1, S2]
    assert all(body[start:start + len(s)] == s for start, s in found)


def test_heading_words_are_removed_from_the_question():
    q = sq.strip_heading_words("Suppliers may fail to deliver components", "Supplier failures")
    assert "Suppliers" in q  # only exact words from the heading are removed
    assert "Supplier" not in sq.strip_heading_words("Supplier delays hurt", "Supplier failures")


def test_gold_is_every_risk_containing_the_sentence_across_filings():
    rows = [
        row("1", "A-new", 0, "Supply chain", S1 + " " + S2),
        row("1", "A-old", 3, "Supply chain", "Different intro. " + S1, newest=False),
        row("1", "A-new", 1, "Other", "Nothing relevant here at all."),
    ]
    qs = sq.make_questions(rows, early=5, late=0)
    gold_sets = [{(g["accession"], g["idx"]) for g in q["gold"]} for q in qs]
    assert {("A-new", 0), ("A-old", 3)} in gold_sets
    assert all(q["group"] == "early" and q["cik"] == "1" for q in qs)


def test_boilerplate_found_in_many_risks_of_one_filing_is_skipped():
    rows = [row("1", "A", i, "Heading", S1) for i in range(4)]
    assert sq.make_questions(rows, early=3, late=0) == []


def test_late_questions_come_from_deep_in_long_risks():
    body = ("Filler words here. " * 150) + S1  # the sentence starts past 2400 characters
    qs = sq.make_questions([row("1", "A", 0, "Head", body)], early=0, late=2)
    assert [q["group"] for q in qs] == ["late"]
    assert qs[0]["risk_chars"] == len(body)


def test_generation_is_repeatable_for_a_seed():
    rows = [row("1", "A", i, "H", f"Intro here. {S1} Extra {i} words. {S2}") for i in range(3)]
    assert sq.make_questions(rows, seed=3) == sq.make_questions(rows, seed=3)
