from __future__ import annotations

from src import config
from src.rag import answer
from src.retriever import RetrievedChunk


class StubRetriever:
    def __init__(self, similarity=None):
        self.similarity = similarity
        self.calls = []

    def retrieve(self, question, top_k=config.TOP_K):
        self.calls.append((question, top_k))
        if self.similarity is None:
            return []
        return [
            RetrievedChunk(
                text="Official policy text.",
                source="handbook.pdf",
                page=4,
                chunk_id="chunk-1",
                similarity=self.similarity,
            )
        ]


class RecordingLLM:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, system_prompt=""):
        self.calls.append((prompt, system_prompt))
        return "The policy answer."


def test_refusal_below_threshold_does_not_call_llm():
    retriever = StubRetriever(similarity=config.THRESHOLD - 0.01)
    llm = RecordingLLM()

    result = answer("Unanswerable question", mode="rag", retriever=retriever, llm=llm, log=False)

    assert result["refused"] is True
    assert result["answer"] == config.REFUSAL_MESSAGE
    assert result["sources"] == []
    assert llm.calls == []
    assert len(retriever.calls) == 1


def test_empty_retrieval_refuses_without_llm():
    llm = RecordingLLM()
    result = answer("Unanswerable question", mode="rag", retriever=StubRetriever(), llm=llm, log=False)
    assert result["refused"] is True
    assert llm.calls == []


def test_threshold_is_inclusive():
    retriever = StubRetriever(similarity=config.THRESHOLD)
    llm = RecordingLLM()

    result = answer("Answerable question", mode="rag", retriever=retriever, llm=llm, log=False)

    assert result["refused"] is False
    assert len(llm.calls) == 1
