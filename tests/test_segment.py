"""Style extraction, risk segmentation, and its quality flags.

The fixtures mimic the markup of a real filing (Apple's 10-K): each line is
a <div> holding one <span> with inline font-weight/font-style. Category
headings are bold, risk headings bold italic, paragraphs plain.
"""

import json

import pytest

from sec_risk_diff import cli, config
from sec_risk_diff.parse.html_text import html_to_lines, html_to_text
from sec_risk_diff.parse.item1a import extract_item_1a
from sec_risk_diff.parse.quality import check_segmentation
from sec_risk_diff.pipeline import process_filing
from sec_risk_diff.segment import MAX_HEADING_CHARS, Risk, Segmentation, segment_item_1a
from sec_risk_diff.store import Manifest

SENTENCE = "Disruption in this area could materially affect the Company's results of operations and financial condition. "
CATEGORY = '<div><span style="font-weight:700">{}</span></div>'
RISK = '<div><span style="font-style:italic;font-weight:700">{}</span></div>'
BOLD_ONLY_RISK = '<div><span style="font-weight:700">{}</span></div>'
BODY = '<div><span style="font-weight:400">{}</span></div>'
TOC = ("<table><tr><td>Item 1A.</td><td>Risk Factors</td><td>5</td></tr>"
       "<tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>9</td></tr></table>")
END = "<div>Item 1B. Unresolved Staff Comments</div><p>None.</p><div>Item 2. Properties</div>"
# Long enough that even a one-risk test filing clears the locator's minimum
# plausible size for a real risk section (parse/item1a.MIN_SECTION_CHARS).
PREAMBLE = ("The following summarizes factors that could affect the Company. " + SENTENCE * 20).strip()


def para(n: int = 4) -> str:
    return SENTENCE * n


STRUCTURE = [
    ("Macroeconomic Risks", [
        ("Global economic conditions could hurt demand.", [para(), para()]),
        ("Trade disputes could raise costs.", [para()]),
    ]),
    ("Business Risks", [
        ("The Company depends on a few suppliers.", [para(), para(), para()]),
    ]),
]


def filing_html(structure=STRUCTURE, *, preamble=PREAMBLE, default_template=RISK, category_template=CATEGORY) -> str:
    parts = ['<div><span style="font-weight:700">Item 1A. Risk Factors</span></div>']
    if preamble:
        parts.append(BODY.format(preamble))
    for category, risks in structure:
        if category:
            parts.append(category_template.format(category))
        for entry in risks:
            heading, paragraphs = entry[0], entry[1]
            template = entry[2] if len(entry) > 2 else default_template
            parts.append(template.format(heading))
            parts += [BODY.format(p) for p in paragraphs]
    return f"<html><body>{TOC}{''.join(parts)}{END}</body></html>"


def parse(html: str):
    lines = html_to_lines(html)
    text = "\n".join(line.text for line in lines)
    section = extract_item_1a(text)
    assert section.status == "found", section.detail
    return lines, text, section, segment_item_1a(lines, section)


# -- style extraction ----------------------------------------------------------


def _single(html: str):
    lines = html_to_lines(f"<html><body>{html}</body></html>")
    assert len(lines) == 1
    return lines[0]


def test_inline_styles_set_bold_and_italic_ratios():
    assert (_single(RISK.format("Heading")).bold, _single(RISK.format("Heading")).italic) == (1.0, 1.0)
    assert (_single(CATEGORY.format("Heading")).bold, _single(CATEGORY.format("Heading")).italic) == (1.0, 0.0)
    assert (_single(BODY.format("Plain text")).bold, _single(BODY.format("Plain text")).italic) == (0.0, 0.0)


def test_semantic_tags_count_as_style():
    assert _single("<p><b>Heading</b></p>").bold == 1.0
    assert _single("<p><strong>Heading</strong></p>").bold == 1.0
    assert _single("<p><i>Heading</i></p>").italic == 1.0
    assert _single("<p><em>Heading</em></p>").italic == 1.0
    assert _single("<h3>Heading</h3>").bold == 1.0


def test_css_class_rules_are_honoured():
    html = ("<html><head><style>.h {font-weight: bold; font-style: italic}</style></head>"
            "<body><p class='h'>Heading</p></body></html>")
    line = html_to_lines(html)[0]
    assert (line.bold, line.italic) == (1.0, 1.0)


def test_the_nearest_ancestor_wins():
    line = _single('<div style="font-weight:700"><span style="font-weight:400">plain inside bold</span></div>')
    assert line.bold == 0.0


def test_inline_style_beats_a_css_class():
    html = ("<html><head><style>.h {font-weight: 700}</style></head>"
            "<body><p class='h' style='font-weight:400'>text</p></body></html>")
    assert html_to_lines(html)[0].bold == 0.0


def test_a_bold_lead_in_followed_by_plain_text_is_partly_bold():
    line = _single("<p><b>Supply chain.</b> The Company depends on suppliers in many regions of the world.</p>")
    assert 0.0 < line.bold < 0.5


def test_styling_never_changes_the_canonical_text_or_leaks_markers():
    styled = filing_html()
    unstyled = styled.replace("font-weight:700", "x:y").replace("font-style:italic", "x:y")
    assert html_to_text(styled) == html_to_text(unstyled)
    assert not any(0xE000 <= ord(ch) <= 0xE0FF for ch in html_to_text(styled))


def test_line_offsets_slice_back_to_the_canonical_text():
    lines = html_to_lines(filing_html())
    text = "\n".join(line.text for line in lines)
    assert all(text[line.start:line.end] == line.text for line in lines)


# -- segmentation ---------------------------------------------------------------


def test_splits_apple_style_markup_into_categories_and_risks():
    _, _, _, seg = parse(filing_html())
    assert seg.categories == ["Macroeconomic Risks", "Business Risks"]
    assert [r.heading for r in seg.risks] == [
        "Global economic conditions could hurt demand.", "Trade disputes could raise costs.",
        "The Company depends on a few suppliers.",
    ]
    assert [r.category for r in seg.risks] == ["Macroeconomic Risks", "Macroeconomic Risks", "Business Risks"]
    assert [r.index for r in seg.risks] == [0, 1, 2]
    assert seg.preamble == PREAMBLE
    assert seg.heading_styles == {"bold+italic": 3}
    assert seg.notes == []


def test_a_risk_body_is_all_the_plain_lines_under_its_heading():
    _, _, _, seg = parse(filing_html())
    assert seg.risks[0].body == "\n".join([para().strip(), para().strip()])
    assert seg.risks[2].body.count("\n") == 2  # three paragraphs


def test_risk_offsets_slice_back_to_heading_and_body():
    _, text, _, seg = parse(filing_html())
    for risk in seg.risks:
        sliced = text[risk.start:risk.end]
        assert sliced.startswith(risk.heading) and sliced.endswith(risk.body)
    assert all(a.end < b.start for a, b in zip(seg.risks, seg.risks[1:]))


def test_every_line_of_the_section_is_accounted_for_exactly_once():
    lines, _, section, seg = parse(filing_html())
    inside = [line for line in lines if line.start >= section.start and line.end <= section.end][1:]  # minus the title
    accounted = (seg.preamble.count("\n") + 1 if seg.preamble else 0) + len(seg.categories) + sum(
        1 + (r.body.count("\n") + 1 if r.body else 0) for r in seg.risks
    )
    assert accounted == len(inside)


def test_a_wrapped_heading_is_merged_back_into_one():
    structure = [("Business Risks", [
        ("The Company depends on suppliers located in", [], RISK),
        ("regions that are subject to disruption.", [para()], RISK),
    ])]
    _, _, _, seg = parse(filing_html(structure))
    assert [r.heading for r in seg.risks] == ["The Company depends on suppliers located in regions that are subject to disruption."]


def test_a_heading_with_no_body_is_kept_and_noted():
    structure = [("Business Risks", [
        ("First risk has a body.", [para()]),
        ("Last risk has no body text at all", []),
    ])]
    _, _, _, seg = parse(filing_html(structure))
    assert seg.risks[-1].body == ""
    assert any("no body text" in note for note in seg.notes)


def test_a_section_without_styled_headings_yields_no_risks_and_says_so():
    unstyled = [(None, [("A plain heading that is not styled.", [para()]), ("Another plain heading.", [para()])])]
    _, _, _, seg = parse(filing_html(unstyled, default_template=BODY))
    assert seg.risks == [] and seg.categories == []
    assert any("no risk headings" in note for note in seg.notes)


def test_a_long_fully_bold_paragraph_is_emphasis_not_a_heading():
    # A fixed 1,000-character paragraph, deliberately NOT derived from the cap:
    # a test that sizes its input from the constant it checks adapts to any
    # change in that constant and can never fail.
    shouting = CATEGORY.format("word " * 200)
    assert MAX_HEADING_CHARS < 1_000
    html = filing_html().replace(BODY.format(para()), shouting + BODY.format(para()), 1)
    _, _, _, seg = parse(html)
    assert len(seg.risks) == 3 and seg.categories == ["Macroeconomic Risks", "Business Risks"]
    assert seg.risks[0].heading == "Global economic conditions could hurt demand."  # not displaced by the shouting line
    assert "word word word" in seg.risks[0].body  # the bold paragraph stayed in the risk's body


def test_a_partly_bold_lead_in_is_body_text_not_a_heading():
    html = filing_html().replace(
        BODY.format(para()), BODY.format(para()) + "<p><b>Supply chain.</b> The Company depends on suppliers worldwide.</p>", 1)
    _, _, _, seg = parse(html)
    assert len(seg.risks) == 3
    assert any("Supply chain." in risk.body for risk in seg.risks)


def test_mixed_heading_styles_are_reported():
    structure = [("Business Risks", [
        ("An italic and bold risk heading.", [para()], RISK),
        ("A bold only risk heading.", [para()], BOLD_ONLY_RISK),
    ])]
    _, _, _, seg = parse(filing_html(structure))
    assert seg.heading_styles == {"bold+italic": 1, "bold": 1}
    assert any("mixed styles" in note for note in seg.notes)


def test_two_back_to_back_risk_style_headings_are_flagged_as_a_suspect_category():
    structure = [(None, [
        ("This risk heading has no body.", []),
        ("This one does have a body.", [para()]),
    ])]
    _, _, _, seg = parse(filing_html(structure))
    assert seg.suspect_categories == 1
    assert any("may be missing its body" in note for note in seg.notes)


# -- sentence mode: the patterns seen in other real filings ---------------------------


def test_the_normal_case_runs_in_sentence_mode_and_tiny_fixtures_fall_back():
    assert parse(filing_html())[3].mode == "sentence"
    two_risks = [("Business Risks", [("First risk heading sentence.", [para()]), ("Second risk heading sentence.", [para()])])]
    assert parse(filing_html(two_risks))[3].mode == "structural"  # fewer than 3 heading sentences


def test_a_label_directly_above_a_same_style_risk_heading_is_a_category_not_part_of_it():
    """Regression (JPMorgan): categories and risks are both bold. An early
    version merged "Credit" into the sentence below it as a wrapped heading."""
    structure = [
        ("Credit", [("The Company could be hurt by a decline in collateral values.", [para()]),
                    ("The Company could suffer credit losses on its loans.", [para()])]),
        ("Liquidity", [("The Company could be unable to fund its operations.", [para()])]),
    ]
    _, _, _, seg = parse(filing_html(structure, default_template=BOLD_ONLY_RISK))
    assert seg.categories == ["Credit", "Liquidity"]
    assert seg.risks[0].heading == "The Company could be hurt by a decline in collateral values."
    assert [r.category for r in seg.risks] == ["Credit", "Credit", "Liquidity"]


def test_a_long_wrapped_heading_is_still_merged_in_sentence_mode():
    long_first_half = "The Company faces significant operational and regulatory risks in many of the jurisdictions where it operates, including"
    assert len(long_first_half) >= 80
    structure = [("Business Risks", [
        (long_first_half, [], RISK),
        ("those that are subject to rapidly changing rules.", [para()], RISK),
        ("A second risk heading sentence.", [para()]),
        ("A third risk heading sentence.", [para()]),
    ])]
    _, _, _, seg = parse(filing_html(structure))
    assert seg.risks[0].heading == f"{long_first_half} those that are subject to rapidly changing rules."
    assert len(seg.risks) == 3


def test_sub_headings_are_kept_inside_the_risk_they_belong_to():
    """Microsoft: the bold-italic lines under a risk are labels (no closing
    punctuation) and belong to that risk's body; they are not risks."""
    def risk(heading, subheadings):
        return (heading, [], BOLD_ONLY_RISK), *[(sub, [para()], RISK) for sub in subheadings]

    entries = [
        *risk("We face intense competition across all markets for our products.", ["Competition in the technology sector", "Business model competition"]),
        *risk("Cyberattacks could lead to reduced revenue and increased costs.", ["Security of our information technology"]),
        *risk("Abuse of our platforms may harm our reputation or user engagement.", ["Other digital safety abuses"]),
    ]
    _, _, _, seg = parse(filing_html([(None, entries)]))
    assert seg.mode == "sentence"
    assert [r.heading for r in seg.risks] == [
        "We face intense competition across all markets for our products.",
        "Cyberattacks could lead to reduced revenue and increased costs.",
        "Abuse of our platforms may harm our reputation or user engagement.",
    ]
    assert "Competition in the technology sector" in seg.risks[0].body
    assert "Business model competition" in seg.risks[0].body
    assert seg.categories == []


def test_a_bold_lead_in_sentence_inside_a_paragraph_is_a_risk_heading():
    lead_ins = "".join(
        f"<p><b>Risk number {n} could materially harm the Company's business.</b> "
        f"{para(2)}</p>" for n in range(1, 4)
    )
    html = filing_html([(None, [])]).replace(END, lead_ins + END)
    lines, text, section, seg = parse(html)
    assert seg.mode == "sentence" and len(seg.risks) == 3
    assert seg.risks[0].heading == "Risk number 1 could materially harm the Company's business."
    assert seg.risks[0].body.startswith("Disruption in this area")  # the plain remainder is the body
    assert text[seg.risks[0].start:seg.risks[0].end].startswith(seg.risks[0].heading)
    assert any("lead-in" in note for note in seg.notes)


def test_a_lead_in_whose_closing_period_is_not_bold_is_still_a_heading():
    """Regression (Microsoft): `<b>...may be harmed</b>. Our reputation...` -
    the bold run stops one character before the sentence ends."""
    lead_ins = "".join(
        f"<p><b>Risk number {n} could materially harm the Company's business</b>. {para(2)}</p>" for n in range(1, 4)
    )
    html = filing_html([(None, [])]).replace(END, lead_ins + END)
    lines, text, section, seg = parse(html)
    assert len(seg.risks) == 3
    assert seg.risks[0].heading == "Risk number 1 could materially harm the Company's business."  # period absorbed
    assert seg.risks[0].body.startswith("Disruption in this area")
    assert text[seg.risks[0].start:seg.risks[0].end].startswith(seg.risks[0].heading)


def test_a_short_run_in_label_in_the_risk_style_is_not_mistaken_for_a_heading():
    # Styled exactly like this filing's risk headings (bold italic) and ending
    # in a period, so only the minimum-length floor keeps it from becoming a risk.
    run_in = '<p><span style="font-style:italic;font-weight:700">Note.</span> ' + para(2) + "</p>"
    html = filing_html().replace(END, run_in + END)
    seg = parse(html)[3]
    assert len(seg.risks) == 3
    assert "Note." in seg.risks[-1].body  # it stayed inside the last risk's body


def test_the_section_title_repeated_as_a_label_is_not_a_category():
    """Real case (Nvidia): a bold "Risk Factors" line right under the item title."""
    html = filing_html().replace(
        BODY.format(PREAMBLE), BODY.format(PREAMBLE) + CATEGORY.format("Risk Factors"), 1)
    _, _, _, seg = parse(html)
    assert "Risk Factors" not in seg.categories
    assert seg.categories == ["Macroeconomic Risks", "Business Risks"]


def test_a_repeated_label_is_dropped_as_a_running_header():
    """JPMorgan repeats a bold "Part I" at the top of every page."""
    running = CATEGORY.format("Part I")
    html = filing_html()
    for marker in (BODY.format(para()),):
        html = html.replace(marker, marker + running, 4)  # lands after several bodies
    _, _, _, seg = parse(html)
    assert all("Part I" not in risk.body for risk in seg.risks)
    assert seg.categories == ["Macroeconomic Risks", "Business Risks"]
    assert any("running header" in note for note in seg.notes)


def test_unstyled_all_caps_lines_are_categories_and_repeated_ones_are_running_headers():
    """Microsoft: categories are plain ALL-CAPS lines (no bold at all), and a
    plain "PART I" repeats on every page."""
    structure = [
        ("STRATEGIC AND COMPETITIVE RISKS", [("We face intense competition in every market we serve.", [para()]),
                                              ("Our investments may not achieve the returns we expect.", [para()])]),
        ("OPERATIONAL RISKS", [("We may experience supply problems in our business.", [para()])]),
    ]
    html = filing_html(structure, default_template=BOLD_ONLY_RISK, category_template=BODY)
    html = html.replace(BODY.format(para()), BODY.format(para()) + BODY.format("PART I"), 4)
    _, _, _, seg = parse(html)
    assert seg.mode == "sentence"
    assert seg.categories == ["STRATEGIC AND COMPETITIVE RISKS", "OPERATIONAL RISKS"]
    assert [r.category for r in seg.risks] == ["STRATEGIC AND COMPETITIVE RISKS"] * 2 + ["OPERATIONAL RISKS"]
    assert all("PART I" not in risk.body for risk in seg.risks)
    assert any("running header" in note for note in seg.notes)


def test_an_all_caps_sentence_is_not_a_label():
    shouted = BODY.format("THE COMPANY MAKES NO WARRANTY OF ANY KIND.")
    html = filing_html().replace(BODY.format(PREAMBLE), BODY.format(PREAMBLE) + shouted, 1)
    _, _, _, seg = parse(html)
    assert "THE COMPANY MAKES NO WARRANTY OF ANY KIND." in seg.preamble
    assert "THE COMPANY MAKES NO WARRANTY OF ANY KIND." not in seg.categories


def test_a_styled_sentence_in_a_different_style_stays_body_text():
    """JPMorgan's italic sentence under "Summary" must not become a risk."""
    italic_sentence = '<div><span style="font-style:italic;font-weight:400">The above summary is subject to the discussion below.</span></div>'
    html = filing_html().replace(BODY.format(PREAMBLE), BODY.format(PREAMBLE) + italic_sentence, 1)
    _, _, _, seg = parse(html)
    assert len(seg.risks) == 3
    assert "The above summary is subject to the discussion below." in seg.preamble


def test_the_most_common_sentence_style_defines_the_risk_level():
    # bold labels (no period) vs bold-italic sentences: the sentences win, so the
    # bold lines are categories, never risks - the opposite of Microsoft, same rule.
    _, _, _, seg = parse(filing_html())
    assert seg.heading_styles == {"bold+italic": 3} and "Macroeconomic Risks" in seg.categories


# -- quality flags ---------------------------------------------------------------


def _risk(index: int, body: str = "body", signature: str = "bold+italic") -> Risk:
    heading = f"The Company could be materially harmed by risk number {index} described here."
    return Risk(index, None, heading, body, index * 10, index * 10 + 5, signature)


def _seg(risks, **kwargs) -> Segmentation:
    return Segmentation("", risks, [], **kwargs)


def _codes(segmentation) -> set[str]:
    return {flag.code for flag in check_segmentation(segmentation)}


def test_a_healthy_segmentation_has_no_flags():
    assert _codes(_seg([_risk(i) for i in range(8)])) == set()


def test_no_risks_is_flagged_as_a_warning_not_an_error():
    flags = check_segmentation(_seg([]))
    assert [(f.code, f.severity) for f in flags] == [("RISKS_NONE", "warn")]


def test_short_topic_label_headings_are_flagged_as_a_format_the_segmenter_may_not_suit():
    """Real case (Exxon): bold run-in topic labels like "Policy and market
    development." were extracted as 'risks' with nothing to warn the reader."""
    labels = ["Restrictions on doing business.", "Policy and market development.", "Project and portfolio management.",
              "Regulatory and litigation risks.", "Exploration and development program."]
    topic_risks = [Risk(i, None, label, "body", i * 10, i * 10 + 5, "bold") for i, label in enumerate(labels)]
    flags = {f.code: f for f in check_segmentation(_seg(topic_risks))}
    assert flags["RISK_HEADINGS_SHORT"].severity == "warn"
    assert "RISK_HEADINGS_SHORT" not in _codes(_seg([_risk(i) for i in range(8)]))  # statement-length headings pass


def test_one_short_heading_among_normal_ones_does_not_trip_the_median_check():
    risks = [_risk(i) for i in range(8)] + [Risk(9, None, "Short one.", "body", 90, 95, "bold+italic")]
    assert "RISK_HEADINGS_SHORT" not in _codes(_seg(risks))


def test_each_segmentation_problem_has_its_own_flag():
    assert "RISKS_FEW" in _codes(_seg([_risk(i) for i in range(2)]))
    assert "RISK_EMPTY_BODY" in _codes(_seg([_risk(i) for i in range(8)] + [_risk(9, body="")]))
    assert "RISK_VERY_LARGE" in _codes(_seg([_risk(i) for i in range(8)] + [_risk(9, body="x" * 25_000)]))
    assert "RISK_STYLES_MIXED" in _codes(_seg([_risk(i) for i in range(7)] + [_risk(8, signature="bold")]))
    assert "CATEGORY_LOOKS_LIKE_RISK" in _codes(_seg([_risk(i) for i in range(8)], suspect_categories=1))


# -- through the pipeline ----------------------------------------------------------


@pytest.fixture
def raw_filing(tmp_path):
    path = tmp_path / "raw" / "0000000009" / "0000000009-24-000001" / "filing.htm"
    path.parent.mkdir(parents=True)
    path.write_text(filing_html(), encoding="utf-8")
    return path


def test_process_filing_writes_risks_json_and_records_the_segmentation(tmp_path, raw_filing):
    manifest = Manifest(tmp_path / "manifest.db")
    processed = process_filing(raw_filing, tmp_path / "processed", manifest=manifest)

    data = json.loads((processed.out_dir / "risks.json").read_text(encoding="utf-8"))
    assert len(data["risks"]) == 3 and data["categories"] == ["Macroeconomic Risks", "Business Risks"]
    assert data["risks"][0]["heading"] == "Global economic conditions could hurt demand."
    row = manifest.list_filings()[0]
    assert row["risk_count"] == 3 and row["category_count"] == 2


def test_a_filing_that_stops_having_item_1a_loses_its_stale_risks(tmp_path, raw_filing):
    manifest = Manifest(tmp_path / "manifest.db")
    processed = process_filing(raw_filing, tmp_path / "processed", manifest=manifest)
    assert (processed.out_dir / "risks.json").exists()

    raw_filing.write_text("<html><body><p>No longer a 10-K.</p></body></html>", encoding="utf-8")
    process_filing(raw_filing, tmp_path / "processed", manifest=manifest)
    assert not (processed.out_dir / "risks.json").exists()
    assert manifest.list_filings()[0]["risk_count"] is None


def test_cli_lists_the_risks_of_a_parsed_filing(tmp_path, raw_filing, monkeypatch, capsys):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.db")

    assert cli.main(["extract", str(raw_filing)]) == 0
    assert "risks:    3 in 2 categories" in capsys.readouterr().out

    assert cli.main(["risks", "0000000009-24-000001"]) == 0
    listing = capsys.readouterr().out
    assert "[Macroeconomic Risks]" in listing and "[Business Risks]" in listing
    assert "The Company depends on a few suppliers." in listing

    assert cli.main(["status"]) == 0
    assert "3 risks" in capsys.readouterr().out

    assert cli.main(["risks", "no-such-accession"]) == 2


# ---- filings whose risks are mostly bold lead-ins (ExxonMobil) ---------------------------------

def lead_in(title, n=2):
    return f"<p><b>{title}</b> {para(n)}</p>"


def exxon_like(titles, *, intro_label=None):
    parts = ""
    if intro_label:
        parts += CATEGORY.format(intro_label) + BODY.format(para(2))
    return filing_html([(None, [])]).replace(END, parts + "".join(lead_in(t) for t in titles) + END)


LONG_TITLES = ["Restrictions on doing business abroad.", "Regulatory and litigation risks to operations.",
               "Technology and lower-emission solutions."]


def test_when_most_headings_are_lead_ins_short_lead_ins_are_risks_too():
    html = exxon_like(["Economic conditions.", "Competition.", "Cybersecurity."] + LONG_TITLES)
    seg = parse(html)[3]
    assert [r.heading for r in seg.risks] == ["Economic conditions.", "Competition.", "Cybersecurity."] + LONG_TITLES
    assert all(r.body.startswith("Disruption in this area") for r in seg.risks)


def test_a_bold_label_followed_by_its_own_paragraph_becomes_a_risk_in_such_filings():
    seg = parse(exxon_like(LONG_TITLES, intro_label="Supply and Demand"))[3]
    assert seg.risks[0].heading == "Supply and Demand" and seg.risks[0].body.startswith("Disruption in this area")
    assert [r.heading for r in seg.risks[1:]] == LONG_TITLES
    assert not seg.preamble.count("Supply and Demand")           # the label is not lost to the preamble


def test_a_label_directly_above_a_heading_is_still_a_category_in_such_filings():
    html = exxon_like(LONG_TITLES).replace(
        lead_in(LONG_TITLES[1]), CATEGORY.format("Climate Change") + lead_in(LONG_TITLES[1]), 1)
    seg = parse(html)[3]
    assert seg.categories == ["Climate Change"]
    assert [r.category for r in seg.risks] == [None, "Climate Change", "Climate Change"]


def test_short_lead_ins_stay_body_text_in_filings_whose_headings_are_whole_lines():
    # Most headings here are full lines, so a short run-in label ("Competition.") is not a risk.
    run_in = "<p><b>Competition.</b> " + para(2) + "</p>"
    html = filing_html().replace(END, run_in + END)
    seg = parse(html)[3]
    assert len(seg.risks) == 3 and "Competition." in seg.risks[-1].body


def test_a_run_in_note_is_still_too_short_even_in_a_lead_in_filing():
    html = exxon_like(LONG_TITLES).replace(lead_in(LONG_TITLES[1]), lead_in(LONG_TITLES[1]) + "<p><b>Note.</b> " + para(1) + "</p>", 1)
    seg = parse(html)[3]
    assert len(seg.risks) == 3 and "Note." in seg.risks[1].body


def mixed(lead_ins, whole_lines):
    """Whole-line bold headings and bold lead-ins together, plus a short lead-in 'Competition.'."""
    body = "".join(BOLD_ONLY_RISK.format(f"Whole line heading number {n} stands alone as a risk.") + BODY.format(para())
                   for n in range(whole_lines))
    body += "".join(lead_in(t) for t in LONG_TITLES[:lead_ins]) + lead_in("Competition.")
    return parse(filing_html([(None, [])]).replace(END, body + END))[3]


def test_two_thirds_lead_ins_is_enough_to_promote_short_lead_ins():
    seg = mixed(lead_ins=2, whole_lines=1)                         # 2 of 3 headings are lead-ins
    assert "Competition." in [r.heading for r in seg.risks]


def test_below_two_thirds_short_lead_ins_stay_body_text():
    seg = mixed(lead_ins=3, whole_lines=2)                         # 3 of 5 = 0.6
    assert "Competition." not in [r.heading for r in seg.risks]
    assert "Competition." in seg.risks[-1].body


def test_a_sub_heading_inside_an_open_risk_stays_in_that_risk_in_lead_in_filings():
    # Microsoft: a risk lead-in, then bold sub-labels ("Competition in the technology sector") with their own text.
    sub = CATEGORY.format("Competition in the technology sector") + BODY.format(para(2))
    html = exxon_like(LONG_TITLES).replace(lead_in(LONG_TITLES[0]), lead_in(LONG_TITLES[0]) + sub, 1)
    seg = parse(html)[3]
    assert [r.heading for r in seg.risks] == LONG_TITLES              # the sub-label did not become a risk
    assert "Competition in the technology sector" in seg.risks[0].body


def test_a_label_only_becomes_a_risk_before_the_first_risk():
    mid = CATEGORY.format("Operational and Other Factors") + BODY.format(para(1))
    html = exxon_like(LONG_TITLES, intro_label="Supply and Demand").replace(lead_in(LONG_TITLES[1]), mid + lead_in(LONG_TITLES[1]), 1)
    seg = parse(html)[3]
    assert [r.heading for r in seg.risks] == ["Supply and Demand"] + LONG_TITLES
    assert "Operational and Other Factors" in seg.risks[1].body       # joined the risk it followed


# ---- relaxed lead-ins: no closing punctuation (Chevron) or a colon (IBM) ---------------------------------

def plain_lead_in(title, n=2):
    return f"<p><b>{title}</b> {para(n)}</p>"


def relaxed_filing(titles, builder=plain_lead_in):
    return filing_html([(None, [])]).replace(END, "".join(builder(t) for t in titles) + END)


CHEVRON = ["Chevron is exposed to the effects of changing commodity prices",
           "The scope of Chevron's business will decline if the company does not develop resources",
           "The company's operations could be disrupted by natural or human causes beyond its control"]
IBM_STYLE = ["Downturn in Economic Environment and Client Spending Budgets Could Impact the Business:",
             "Failure of Innovation Initiatives Could Impact the Long-Term Success of the Company:",
             "Damage to the Company's Reputation Could Impact the Company's Business Results:"]


def test_bold_lead_ins_without_closing_punctuation_are_headings_when_few_risks_were_found():
    seg = parse(relaxed_filing(CHEVRON))[3]
    assert [r.heading for r in seg.risks] == CHEVRON
    assert all(r.body.startswith("Disruption in this area") for r in seg.risks)
    assert any("relaxed rule" in note for note in seg.notes)


def test_colon_ended_bold_lead_ins_are_headings_too():
    seg = parse(relaxed_filing(IBM_STYLE))[3]
    assert [r.heading for r in seg.risks] == IBM_STYLE


def test_the_relaxed_rule_does_not_change_filings_the_normal_rules_already_split_well():
    many = [f"Risk number {n} could materially harm the Company's business." for n in range(10)]
    seg = parse(relaxed_filing(many))[3]
    assert len(seg.risks) == 10 and not any("relaxed rule" in note for note in seg.notes)


def test_a_short_bold_phrase_without_punctuation_is_not_a_relaxed_heading():
    seg = parse(relaxed_filing(["Supply chain", "Competition", "Currency"]))[3]
    assert len(seg.risks) <= 1                                    # under 40 characters: a label, not a heading


def test_the_relaxed_rule_is_not_tried_when_the_normal_rules_found_enough_risks():
    normal = [f"Risk number {n} could materially harm the Company's business." for n in range(9)]
    loose = ["A long bold phrase that has no closing punctuation at all"] * 3
    seg = parse(relaxed_filing(normal + loose))[3]
    assert [r.heading for r in seg.risks] == normal              # the loose phrases stayed body text


def test_relaxed_lead_ins_need_at_least_forty_characters():
    title = "A lead in of thirty five characters"            # 35 characters: above the normal floor, below the relaxed one
    assert 30 <= len(title) < 40
    assert len(parse(relaxed_filing([title] * 3))[3].risks) <= 1


def lower_case_remainder(title):
    return f"<p><b>{title}</b> disruption in this area could materially affect the Company's results of operations. {para(1)}</p>"


def test_a_colon_makes_a_lead_in_a_heading_even_when_the_text_after_it_is_lower_case():
    seg = parse(relaxed_filing(IBM_STYLE, lower_case_remainder))[3]
    assert [r.heading for r in seg.risks] == IBM_STYLE


def test_without_a_colon_a_lower_case_continuation_means_it_is_not_a_heading():
    seg = parse(relaxed_filing(CHEVRON, lower_case_remainder))[3]
    assert len(seg.risks) <= 1


# --- run-in layout: "RISK FACTORS." is a capitalised heading run into its first sentence (GE) ---

_S = "Our results could be materially affected if this risk occurs in one of the markets where we operate and sell. "


def _runin_filing() -> str:
    def risk(i):
        return f"<p><b><i>Risk number {i} could harm our results.</i></b> {_S * 3}</p>"

    body = (
        "<p>Some business text.</p>"
        "<p>RISK FACTORS. Our business is subject to many risks, described below, that could affect us.</p>"
        "<p><b>STRATEGIC RISKS.</b></p><p>The following strategic intro sentence is not a risk.</p>"
        + "".join(risk(i) for i in range(6))
        + "<p><b>OPERATIONAL RISKS.</b></p><p>Operational intro sentence is not a risk either.</p>"
        + "".join(risk(i) for i in range(6, 12))
        + "<p><b>2019 Form 10-K 12</b></p>"
        + "<p>LEGAL PROCEEDINGS. We are party to proceedings. " + _S * 10 + "</p>"
    )
    return f"<html><body>{body}</body></html>"


def test_run_in_risk_factors_heading_is_found_and_stops_at_the_next_run_in_title():
    html = _runin_filing()
    item = extract_item_1a(html_to_text(html))
    assert item.status == "found" and "run-in" in item.detail
    assert "LEGAL PROCEEDINGS" not in item.text and "Risk number 11" in item.text


def test_caps_category_labels_group_risks_and_their_intros_and_page_footers_are_dropped():
    html = _runin_filing()
    seg = segment_item_1a(html_to_lines(html), extract_item_1a(html_to_text(html)))
    assert seg.categories == ["STRATEGIC RISKS.", "OPERATIONAL RISKS."]
    assert len(seg.risks) == 12
    assert [r.category for r in seg.risks] == ["STRATEGIC RISKS."] * 6 + ["OPERATIONAL RISKS."] * 6
    everything = " ".join(r.heading + " " + r.body for r in seg.risks)
    assert "intro sentence" not in everything and "Form 10-K" not in everything
