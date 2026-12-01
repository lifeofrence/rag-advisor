from __future__ import annotations

from src.ingest import _sync_source, build_chunks_from_pages


class FakeEmbedder:
    def encode(self, texts):
        return [[0.1, 0.2] for _ in texts]


class FakeCollection:
    def __init__(self):
        self.rows = {}

    def get(self, where=None, include=None):
        source = (where or {}).get("source")
        ids = [
            chunk_id
            for chunk_id, row in self.rows.items()
            if source is None or row["metadata"].get("source") == source
        ]
        return {"ids": ids}

    def delete(self, ids):
        for chunk_id in ids:
            self.rows.pop(chunk_id, None)

    def upsert(self, ids, embeddings, documents, metadatas):
        for chunk_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
            self.rows[chunk_id] = {
                "embedding": embedding,
                "document": document,
                "metadata": metadata,
            }

    def count(self):
        return len(self.rows)


def test_reingesting_same_source_does_not_duplicate_or_leave_stale_chunks():
    collection = FakeCollection()
    embedder = FakeEmbedder()
    first = build_chunks_from_pages(
        "handbook.pdf", [(1, " ".join("word{}".format(i) for i in range(25)))],
        words_per_chunk=10, overlap=3,
    )

    _sync_source(collection, "handbook.pdf", first, embedder, batch_size=2)
    assert collection.count() == len(first)

    _sync_source(collection, "handbook.pdf", first, embedder, batch_size=2)
    assert collection.count() == len(first)

    shorter = build_chunks_from_pages(
        "handbook.pdf", [(1, "just a short replacement page")],
        words_per_chunk=10, overlap=3,
    )
    _sync_source(collection, "handbook.pdf", shorter, embedder, batch_size=2)

    assert collection.count() == len(shorter)
    assert all(row["metadata"]["source"] == "handbook.pdf" for row in collection.rows.values())


def test_ingest_all_with_no_pdfs_reports_existing_count(tmp_path):
    from src.ingest import ingest_all

    collection = FakeCollection()
    collection.rows["existing"] = {
        "embedding": [0.1, 0.2],
        "document": "existing chunk",
        "metadata": {"source": "old.pdf", "page": 1, "chunk_id": "existing"},
    }

    result = ingest_all(documents_dir=tmp_path, collection=collection)

    assert result["pdfs"] == 0
    assert result["collection_count"] == 1
