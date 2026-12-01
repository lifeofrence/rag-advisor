from __future__ import annotations

import pytest

from src.retriever import Retriever


class FakeEmbedder:
    def __init__(self):
        self.seen = []

    def encode(self, texts):
        self.seen.append(list(texts))
        return [[0.1, 0.2, 0.3]]


class FakeCollection:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def test_retriever_converts_cosine_distance_to_similarity():
    collection = FakeCollection(
        {
            "documents": [["first chunk", "second chunk"]],
            "metadatas": [
                [
                    {"source": "a.pdf", "page": 3, "chunk_id": "c1"},
                    {"source": "b.pdf", "page": 8, "chunk_id": "c2"},
                ]
            ],
            "distances": [[0.2, 0.7]],
        }
    )
    embedder = FakeEmbedder()
    retriever = Retriever(collection=collection, embedder=embedder)

    results = retriever.retrieve("question", top_k=2)

    assert [result.similarity for result in results] == pytest.approx([0.8, 0.3])
    assert results[0].source == "a.pdf"
    assert results[0].page == 3
    assert results[0].chunk_id == "c1"
    assert embedder.seen == [["question"]]
    assert collection.calls[0]["n_results"] == 2


def test_retriever_returns_empty_for_blank_question():
    retriever = Retriever(collection=FakeCollection({}), embedder=FakeEmbedder())
    assert retriever.retrieve("   ") == []
