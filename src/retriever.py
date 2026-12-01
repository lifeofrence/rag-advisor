"""Query embedding and cosine-similarity retrieval from ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

from . import config
from .ingest import get_collection, get_embedder


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page: int
    chunk_id: str
    similarity: float


class Retriever:
    """Small injectable wrapper so retrieval can be tested without Chroma."""

    def __init__(self, collection: Any = None, embedder: Any = None) -> None:
        self._collection = collection
        self._embedder = embedder

    def _get_collection(self) -> Any:
        return self._collection if self._collection is not None else get_collection()

    def _get_embedder(self) -> Any:
        return self._embedder if self._embedder is not None else get_embedder()

    def retrieve(self, question: str, top_k: int = config.TOP_K) -> List[RetrievedChunk]:
        if not question or not question.strip():
            return []
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_vector = self._get_embedder().encode([question])[0]
        result = self._get_collection().query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = (result.get("documents") or [[]])[0] or []
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []

        chunks: List[RetrievedChunk] = []
        for index, text in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) else {}
            metadata = metadata or {}
            distance = float(distances[index]) if index < len(distances) else 2.0
            similarity = max(-1.0, min(1.0, 1.0 - distance))
            try:
                page = int(metadata.get("page", 0))
            except (TypeError, ValueError):
                page = 0
            chunks.append(
                RetrievedChunk(
                    text=text or "",
                    source=str(metadata.get("source", "unknown")),
                    page=page,
                    chunk_id=str(metadata.get("chunk_id", "")),
                    similarity=similarity,
                )
            )

        chunks.sort(key=lambda item: item.similarity, reverse=True)
        return chunks


def get_retriever() -> Retriever:
    return Retriever()
