from __future__ import annotations

from src import config
from src.rag import answer
from src.retriever import RetrievedChunk


class StubRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question, top_k=config.TOP_K):
        return self.chunks


class NoCitationLLM:
    def generate(self, prompt, system_prompt=""):
        return "Students must complete 30 credit points."


def _chunk(text, source, page, similarity):
    return RetrievedChunk(
        text=text,
        source=source,
        page=page,
        chunk_id="{}-{}".format(source, page),
        similarity=similarity,
    )


def test_citations_are_always_present_on_grounded_answers():
    chunks = [
        _chunk("Credit rule.", "handbook.pdf", 12, 0.91),
        _chunk("Another rule.", "calendar.pdf", 2, 0.82),
        _chunk("Duplicate page.", "handbook.pdf", 12, 0.71),
    ]

    result = answer(
        "How many credits?",
        mode="rag",
        retriever=StubRetriever(chunks),
        llm=NoCitationLLM(),
        log=False,
    )

    assert result["refused"] is False
    assert "Sources:" in result["answer"]
    assert "handbook.pdf, page 12" in result["answer"]
    assert "calendar.pdf, page 2" in result["answer"]
    assert result["sources"] == [
        {"source": "handbook.pdf", "page": 12, "score": 0.91},
        {"source": "calendar.pdf", "page": 2, "score": 0.82},
    ]


def test_baseline_does_not_retrieve_and_has_no_sources():
    class ExplodingRetriever:
        def retrieve(self, question, top_k=config.TOP_K):
            raise AssertionError("baseline must not retrieve")

    result = answer(
        "General question",
        mode="baseline",
        retriever=ExplodingRetriever(),
        llm=NoCitationLLM(),
        log=False,
    )

    assert result["sources"] == []
    assert result["refused"] is False
    assert result["answer"] == "Students must complete 30 credit points."
