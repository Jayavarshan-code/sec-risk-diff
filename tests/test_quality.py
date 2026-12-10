from sec_risk_diff.parse.item1a import Item1A
from sec_risk_diff.parse.quality import QualityThresholds, check_filing, has_errors


def _found(size: int = 10_000) -> Item1A:
    return Item1A("found", "r" * size, 100, 100 + size, f"{size} chars")


def _codes(flags):
    return {f.code for f in flags}


def test_a_healthy_filing_has_no_flags():
    assert check_filing("t" * 100_000, _found()) == []


def test_short_document_is_flagged_as_a_warning():
    flags = check_filing("t" * 1_000, _found(200))
    assert "FULL_TEXT_SHORT" in _codes(flags)
    assert not has_errors(flags)


def test_missing_item_1a_is_an_error():
    flags = check_filing("t" * 100_000, Item1A("not_found", "", -1, -1, "no heading"))
    assert "ITEM_1A_NOT_FOUND" in _codes(flags)
    assert has_errors(flags)


def test_not_required_is_informational_not_an_error():
    flags = check_filing("t" * 100_000, Item1A("not_required", "", 5, 50, "smaller reporting company"))
    assert _codes(flags) == {"ITEM_1A_NOT_REQUIRED"}
    assert not has_errors(flags)


def test_suspiciously_small_section_is_a_warning():
    assert "ITEM_1A_SHORT" in _codes(check_filing("t" * 100_000, _found(2_000)))


def test_section_that_is_most_of_the_document_is_a_warning():
    assert "ITEM_1A_LARGE_SHARE" in _codes(check_filing("t" * 20_000, _found(15_000)))


def test_mis_decoded_text_is_an_error():
    damaged = ("Itâ€™s fine. " * 500) + ("clean text " * 3_000)  # about 1% of the text is damaged
    flags = check_filing(damaged, _found())
    assert "ENCODING_SUSPECT" in _codes(flags)
    assert has_errors(flags)


def test_a_few_stray_bad_characters_do_not_block_a_filing():
    mostly_clean = ("Itâ€™s fine. " * 20) + ("clean text " * 20_000)  # about 0.01% damaged
    assert "ENCODING_SUSPECT" not in _codes(check_filing(mostly_clean, _found()))


def test_replacement_characters_also_count_as_damage():
    damaged = ("�" * 200) + ("clean text " * 10_000)
    assert "ENCODING_SUSPECT" in _codes(check_filing(damaged, _found()))


def test_thresholds_are_tunable_without_code_changes():
    relaxed = QualityThresholds(min_full_chars=10, min_item1a_chars=10)
    assert check_filing("t" * 1_000, _found(200), relaxed) == []
