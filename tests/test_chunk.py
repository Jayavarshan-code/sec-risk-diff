import pytest

from sec_risk_diff.chunk import chunk_text


def _paragraphs(n: int, length: int = 100) -> str:
    return "\n".join((f"P{i} " + "word " * length)[:length].strip() + "." for i in range(n))


def test_empty_and_blank_input_yield_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("\n  \n\n") == []


def test_every_chunk_is_an_exact_slice_of_the_source():
    text = _paragraphs(30)
    chunks = chunk_text(text, max_chars=350, overlap_chars=120)
    assert len(chunks) > 3
    for chunk in chunks:
        assert chunk.text == text[chunk.start:chunk.end]
        assert len(chunk.text) <= 350


def test_chunks_advance_and_indexes_are_sequential():
    chunks = chunk_text(_paragraphs(30), max_chars=350, overlap_chars=120)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    starts = [c.start for c in chunks]
    assert starts == sorted(set(starts))  # strictly increasing: no chunk repeats or goes backwards


def test_overlap_repeats_trailing_paragraphs_at_the_next_chunk_start():
    chunks = chunk_text(_paragraphs(30), max_chars=350, overlap_chars=120)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:]))


def test_zero_overlap_means_no_shared_text():
    chunks = chunk_text(_paragraphs(30), max_chars=350, overlap_chars=0)
    assert all(b.start >= a.end for a, b in zip(chunks, chunks[1:]))


def test_no_non_whitespace_character_is_lost():
    text = _paragraphs(25) + "\n" + ("A long sentence about risk. " * 80)
    chunks = chunk_text(text, max_chars=300, overlap_chars=60)
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start, chunk.end))
    missing = [i for i, ch in enumerate(text) if not ch.isspace() and i not in covered]
    assert missing == []


def test_one_long_paragraph_is_split_on_sentences():
    text = "This is a sentence about supply risk. " * 60
    chunks = chunk_text(text, max_chars=400, overlap_chars=0)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 for c in chunks)
    assert all(c.text.rstrip().endswith(".") for c in chunks)  # cuts land on sentence ends


def test_text_with_no_break_points_is_hard_split_and_terminates():
    text = "x" * 5000
    chunks = chunk_text(text, max_chars=500, overlap_chars=0)
    assert all(len(c.text) <= 500 for c in chunks)
    assert "".join(c.text for c in chunks) == text


def test_large_overlap_relative_to_chunk_size_still_makes_progress():
    chunks = chunk_text(_paragraphs(40, length=60), max_chars=100, overlap_chars=99)
    assert len(chunks) >= 40  # roughly one new paragraph per chunk, and it terminated


def test_invalid_sizes_are_rejected():
    with pytest.raises(ValueError):
        chunk_text("text", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("text", max_chars=100, overlap_chars=100)
    with pytest.raises(ValueError):
        chunk_text("text", max_chars=100, overlap_chars=-1)
