"""Tests for the corpus access and the chunking of contract texts."""

import pytest

from contract_agent.corpus import chunk_text, load_contract_text, load_manifest

# A synthetic text with paragraphs, sentences and spaces, long enough for many chunks.
SAMPLE = "\n\n".join(
    f"Section {i}. " + f"The parties agree to the terms of clause number {i}. " * 12
    for i in range(1, 15)
)


def assert_chunks_are_valid(text: str, size: int = 1200, overlap: int = 200):
    """Shared checks: offsets, full coverage, no empty chunk, bounded size."""
    chunks = chunk_text(text, size, overlap)
    covered = [False] * len(text)
    for position, chunk in enumerate(chunks):
        assert chunk.index == position
        assert chunk.text == text[chunk.start : chunk.end]  # offsets can be used to cite
        assert chunk.text.strip(), "no empty or blank chunk"
        assert len(chunk.text) <= size
        for i in range(chunk.start, chunk.end):
            covered[i] = True
    assert all(covered), "every character must be inside at least one chunk"
    return chunks


def test_chunks_cover_synthetic_text_with_overlap():
    chunks = assert_chunks_are_valid(SAMPLE)
    assert len(chunks) > 5
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.start < previous.end  # consecutive chunks overlap
        assert current.start > previous.start  # and always move forward


def test_chunks_cover_a_real_contract():
    chunks = assert_chunks_are_valid(load_contract_text("C001"))
    assert chunks[0].start == 0
    assert chunks[-1].end == len(load_contract_text("C001"))


def test_chunks_do_not_start_in_the_middle_of_a_word():
    for chunk in chunk_text(SAMPLE)[1:]:
        assert SAMPLE[chunk.start - 1].isspace()


def test_text_without_spaces_still_terminates_and_is_covered():
    assert_chunks_are_valid("x" * 5000)


def test_short_text_gives_one_chunk():
    chunks = chunk_text("A short contract.")
    assert len(chunks) == 1
    assert (chunks[0].start, chunks[0].end, chunks[0].text) == (0, 17, "A short contract.")


def test_empty_or_blank_text_gives_no_chunk():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


@pytest.mark.parametrize(("size", "overlap"), [(200, 200), (100, 200)])
def test_size_must_be_larger_than_overlap(size, overlap):
    with pytest.raises(ValueError):
        chunk_text(SAMPLE, size=size, overlap=overlap)


def test_manifest_has_60_contracts_matching_the_files():
    manifest = load_manifest()
    assert len(manifest) == 60
    assert list(manifest)[:2] == ["C001", "C002"]
    info = manifest["C001"]
    assert info.document_name == "ENDORSEMENT AGREEMENT"
    assert info.n_chars == len(load_contract_text("C001"))


def test_unknown_contract_id_raises_key_error():
    with pytest.raises(KeyError):
        load_contract_text("C999")
