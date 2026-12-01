"""PDF ingestion: page-preserving text extraction, chunking, and Chroma upserts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from . import config


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int
    chunk_id: str

    def metadata(self) -> Dict[str, Union[str, int]]:
        return {
            "source": self.source,
            "page": self.page,
            "chunk_id": self.chunk_id,
        }


def chunk_words(
    text: str,
    chunk_words: int = config.CHUNK_WORDS,
    overlap: int = config.OVERLAP,
) -> List[str]:
    """Split text into word chunks with a fixed overlap.

    The stride is ``chunk_words - overlap``.  A trailing chunk is not emitted
    when it would only repeat the tail of the previous chunk.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be zero or greater")
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")

    words = text.split()
    if not words:
        return []

    stride = chunk_words - overlap
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += stride
    return chunks


def extract_pdf_pages(path: Union[str, Path]) -> List[Tuple[int, str]]:
    """Return ``(page_number, text)`` pairs, with 1-based page numbers."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: List[Tuple[int, str]] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append((index, text))
    return pages


def _make_chunk_id(source: str, page: int, index: int, text: str) -> str:
    payload = "{}\x1f{}\x1f{}\x1f{}".format(source, page, index, text)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_chunks_from_pages(
    source: str,
    pages: Iterable[Tuple[int, str]],
    words_per_chunk: int = config.CHUNK_WORDS,
    overlap: int = config.OVERLAP,
) -> List[Chunk]:
    """Build page-scoped chunks with stable IDs.

    Chunks never span page boundaries, so every citation page is exact.
    """
    chunks: List[Chunk] = []
    for page_number, text in pages:
        for index, chunk_text in enumerate(chunk_words(text, words_per_chunk, overlap)):
            chunks.append(
                Chunk(
                    text=chunk_text,
                    source=source,
                    page=int(page_number),
                    chunk_id=_make_chunk_id(source, int(page_number), index, chunk_text),
                )
            )
    return chunks


def build_chunks_from_pdf(
    path: Union[str, Path],
    words_per_chunk: int = config.CHUNK_WORDS,
    overlap: int = config.OVERLAP,
) -> List[Chunk]:
    pdf_path = Path(path)
    return build_chunks_from_pages(
        source=pdf_path.name,
        pages=extract_pdf_pages(pdf_path),
        words_per_chunk=words_per_chunk,
        overlap=overlap,
    )


class SentenceTransformerEmbedder:
    """Lazy wrapper around sentence-transformers."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [[float(value) for value in vector] for vector in vectors]


_EMBEDDER: Optional[SentenceTransformerEmbedder] = None
_CHROMA_CLIENT: Any = None


def get_embedder() -> SentenceTransformerEmbedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformerEmbedder()
    return _EMBEDDER


def get_chroma_client() -> Any:
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        import chromadb

        config.ensure_directories()
        _CHROMA_CLIENT = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _CHROMA_CLIENT


def get_collection(reset: bool = False) -> Any:
    client = get_chroma_client()
    if reset:
        try:
            client.delete_collection(name=config.COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _sync_source(
    collection: Any,
    source: str,
    chunks: List[Chunk],
    embedder: Any,
    batch_size: int,
) -> None:
    """Upsert a source's chunks and remove stale chunks from earlier runs."""
    try:
        existing = collection.get(where={"source": source})
        existing_ids = set(existing.get("ids") or [])
    except Exception:
        existing_ids = set()

    new_ids = {chunk.chunk_id for chunk in chunks}
    stale_ids = sorted(existing_ids - new_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk.text for chunk in batch]
        embeddings = embedder.encode(texts)
        if len(embeddings) != len(batch):
            raise RuntimeError("embedder returned a different number of vectors than texts")
        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=embeddings,
            documents=texts,
            metadatas=[chunk.metadata() for chunk in batch],
        )


def ingest_all(
    documents_dir: Optional[Union[str, Path]] = None,
    reset: bool = False,
    embedder: Any = None,
    collection: Any = None,
    batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Ingest every PDF in a directory.

    With ``reset=True`` the whole collection is rebuilt, which also removes
    chunks belonging to deleted PDFs.  Without reset, each present PDF is
    synchronised by deterministic chunk ID, so re-runs remain idempotent.
    """
    source_dir = Path(documents_dir) if documents_dir is not None else config.DOCUMENTS_DIR
    stats: Dict[str, Any] = {
        "documents_dir": str(source_dir),
        "pdfs": 0,
        "pages": 0,
        "chunks": 0,
        "empty_pages": [],
        "errors": [],
        "collection_count": 0,
    }

    if not source_dir.exists():
        stats["errors"].append({"source": str(source_dir), "error": "documents directory does not exist"})
        return stats

    pdf_paths = sorted(
        path for path in source_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"
    )
    stats["pdfs"] = len(pdf_paths)
    if not pdf_paths:
        try:
            if reset:
                active = collection if collection is not None else get_collection(reset=True)
            else:
                active = collection if collection is not None else get_collection()
            stats["collection_count"] = int(active.count())
        except Exception:
            pass
        return stats

    active_collection = collection if collection is not None else get_collection(reset=reset)
    active_embedder = embedder if embedder is not None else get_embedder()
    size = batch_size or config.EMBED_BATCH_SIZE

    for pdf_path in pdf_paths:
        try:
            pages = extract_pdf_pages(pdf_path)
            stats["pages"] += len(pages)
            for page_number, text in pages:
                if not text.strip():
                    stats["empty_pages"].append({"source": pdf_path.name, "page": page_number})
            chunks = build_chunks_from_pages(pdf_path.name, pages)
            _sync_source(active_collection, pdf_path.name, chunks, active_embedder, size)
            stats["chunks"] += len(chunks)
        except Exception as exc:
            stats["errors"].append({"source": pdf_path.name, "error": str(exc)})

    try:
        stats["collection_count"] = int(active_collection.count())
    except Exception:
        stats["collection_count"] = stats["chunks"]

    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest official PDFs into ChromaDB.")
    parser.add_argument("--reset", action="store_true", help="delete and rebuild the collection first")
    parser.add_argument("--documents", default=None, help="override DOCUMENTS_DIR")
    args = parser.parse_args(argv)

    result = ingest_all(documents_dir=args.documents, reset=args.reset)
    print(json.dumps(result, indent=2))
    if result.get("errors"):
        return 1
    if result.get("pdfs", 0) == 0:
        print("No PDFs found. Add official documents to the documents/ directory.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
