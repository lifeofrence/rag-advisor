from __future__ import annotations

import pytest

from src.ingest import build_chunks_from_pages, chunk_words


def test_chunk_words_keeps_overlap_and_covers_text():
    words = ["w{}".format(index) for index in range(25)]
    chunks = chunk_words(" ".join(words), chunk_words=10, overlap=3)

    assert len(chunks) == 4
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]
    assert chunks[1].split()[-3:] == chunks[2].split()[:3]
    assert chunks[2].split()[-3:] == chunks[3].split()[:3]
    assert chunks[0].split()[0] == "w0"
    assert chunks[-1].split()[-1] == "w24"


def test_chunk_words_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_words("a b c", chunk_words=2, overlap=2)
    with pytest.raises(ValueError):
        chunk_words("a b c", chunk_words=0, overlap=0)


def test_chunk_metadata_is_page_scoped_and_stable():
    pages = [(1, "one two three four"), (2, "five six")]
    chunks = build_chunks_from_pages(
        "handbook.pdf", pages, words_per_chunk=2, overlap=1
    )

    assert [chunk.page for chunk in chunks] == [1, 1, 1, 2]
    assert all(chunk.source == "handbook.pdf" for chunk in chunks)
    assert chunks[-1].text == "five six"
    assert all(chunk.chunk_id for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)

    repeated = build_chunks_from_pages(
        "handbook.pdf", pages, words_per_chunk=2, overlap=1
    )
    assert [chunk.chunk_id for chunk in chunks] == [chunk.chunk_id for chunk in repeated]
    assert [chunk.metadata() for chunk in chunks] == [chunk.metadata() for chunk in repeated]


def test_empty_pages_produce_no_chunks():
    assert build_chunks_from_pages("empty.pdf", [(1, ""), (2, "   ")]) == []
