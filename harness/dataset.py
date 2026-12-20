"""Dataset loading, validation, hashing, and document chunking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

QueryType = Literal["factual", "multi_hop", "unanswerable"]


class CorpusDoc(BaseModel):
    """A single document in the frozen evaluation corpus."""

    doc_id: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=10)
    source: str = Field(default="self-authored")


class Chunk(BaseModel):
    """A word-window chunk derived from a CorpusDoc."""

    chunk_id: str
    doc_id: str
    topic: str
    title: str
    text: str
    chunk_index: int
    start_word: int
    end_word: int


class EvalItem(BaseModel):
    """A single labeled QA pair in the evaluation dataset."""

    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=5)
    expected_answer: str = Field(..., min_length=1)
    source_doc_ids: list[str] = Field(default_factory=list)
    query_type: QueryType
    key_facts: list[str] = Field(default_factory=list)

    @field_validator("source_doc_ids")
    @classmethod
    def deduplicate_doc_ids(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in value:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out

    @model_validator(mode="after")
    def validate_query_type_contract(self) -> "EvalItem":
        if self.query_type == "unanswerable" and self.source_doc_ids:
            raise ValueError(
                f"Unanswerable item '{self.id}' must have empty source_doc_ids."
            )
        if self.query_type == "factual" and len(self.source_doc_ids) < 1:
            raise ValueError(
                f"Factual item '{self.id}' must reference at least one source_doc_id."
            )
        if self.query_type == "multi_hop" and len(self.source_doc_ids) < 2:
            raise ValueError(
                f"Multi-hop item '{self.id}' must reference at least two source_doc_ids."
            )
        return self


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return records


def load_corpus(path: str | Path) -> list[CorpusDoc]:
    """Load and validate corpus JSONL, ensuring unique doc_ids."""
    p = Path(path)
    docs = [CorpusDoc.model_validate(row) for row in _read_jsonl(p)]
    if not docs:
        raise ValueError(f"Corpus file is empty: {p}")
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"Duplicate doc_id '{doc.doc_id}' in {p}")
        seen.add(doc.doc_id)
    return docs


def load_eval_dataset(
    path: str | Path,
    corpus_docs: list[CorpusDoc] | None = None,
) -> list[EvalItem]:
    """Load and validate eval QA JSONL.

    If ``corpus_docs`` is supplied, verifies every referenced ``source_doc_id``
    exists in the corpus.
    """
    p = Path(path)
    items = [EvalItem.model_validate(row) for row in _read_jsonl(p)]
    if not items:
        raise ValueError(f"Eval dataset is empty: {p}")
    seen_ids: set[str] = set()
    for item in items:
        if item.id in seen_ids:
            raise ValueError(f"Duplicate eval item id '{item.id}' in {p}")
        seen_ids.add(item.id)

    if corpus_docs is not None:
        valid_doc_ids = {doc.doc_id for doc in corpus_docs}
        for item in items:
            missing = [d for d in item.source_doc_ids if d not in valid_doc_ids]
            if missing:
                raise ValueError(
                    f"Eval item '{item.id}' references unknown doc_ids: {missing}"
                )
    return items


def compute_corpus_hash(docs: list[CorpusDoc]) -> str:
    """Compute a stable SHA-256 hash over canonical sorted corpus records."""
    ordered = sorted(docs, key=lambda d: d.doc_id)
    payload = json.dumps(
        [d.model_dump() for d in ordered],
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_file_hash(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def chunk_documents(
    docs: list[CorpusDoc],
    chunk_size: int = 80,
    overlap: int = 15,
) -> list[Chunk]:
    """Split documents into overlapping word-window chunks.

    Args:
        docs: Corpus documents to split.
        chunk_size: Maximum words per chunk (> 0).
        overlap: Number of overlapping words between adjacent chunks
            (must satisfy 0 <= overlap < chunk_size).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for doc in docs:
        words = doc.text.split()
        if not words:
            continue
        if len(words) <= chunk_size:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::0",
                    doc_id=doc.doc_id,
                    topic=doc.topic,
                    title=doc.title,
                    text=doc.text,
                    chunk_index=0,
                    start_word=0,
                    end_word=len(words),
                )
            )
            continue

        start = 0
        idx = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{idx}",
                    doc_id=doc.doc_id,
                    topic=doc.topic,
                    title=doc.title,
                    text=chunk_text,
                    chunk_index=idx,
                    start_word=start,
                    end_word=end,
                )
            )
            if end == len(words):
                break
            start += step
            idx += 1
    return chunks
