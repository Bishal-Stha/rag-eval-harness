"""Unit tests for corpus loading, validation, hashing, and chunking."""

from pathlib import Path

import pytest

from harness.dataset import (
    CorpusDoc,
    chunk_documents,
    compute_corpus_hash,
    load_corpus,
    load_eval_dataset,
)


def test_frozen_dataset_loads_and_validates() -> None:
    root = Path(__file__).resolve().parent.parent
    docs = load_corpus(root / "data" / "corpus.jsonl")
    items = load_eval_dataset(root / "data" / "eval_dataset.jsonl", corpus_docs=docs)

    assert len(docs) == 30
    assert len(items) == 50
    assert sum(1 for i in items if i.query_type == "factual") == 38
    assert sum(1 for i in items if i.query_type == "multi_hop") == 7
    assert sum(1 for i in items if i.query_type == "unanswerable") == 5


def test_corpus_hash_is_order_independent() -> None:
    d1 = CorpusDoc(doc_id="a", topic="t", title="A", text="alpha beta gamma delta epsilon")
    d2 = CorpusDoc(doc_id="b", topic="t", title="B", text="zeta eta theta iota kappa")
    assert compute_corpus_hash([d1, d2]) == compute_corpus_hash([d2, d1])


def test_chunk_documents_respects_size_and_overlap() -> None:
    words = [f"w{i}" for i in range(10)]
    doc = CorpusDoc(doc_id="d1", topic="t", title="T", text=" ".join(words))
    chunks = chunk_documents([doc], chunk_size=4, overlap=1)
    # Windows: [0:4], [3:7], [6:10]
    assert len(chunks) == 3
    assert chunks[0].text == "w0 w1 w2 w3"
    assert chunks[1].text == "w3 w4 w5 w6"
    assert chunks[2].text == "w6 w7 w8 w9"


def test_chunk_documents_invalid_params() -> None:
    doc = CorpusDoc(doc_id="d1", topic="t", title="T", text="one two three four five")
    with pytest.raises(ValueError):
        chunk_documents([doc], chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_documents([doc], chunk_size=5, overlap=5)


def test_eval_dataset_rejects_unknown_doc_id(tmp_path: Path) -> None:
    corpus_file = tmp_path / "c.jsonl"
    eval_file = tmp_path / "e.jsonl"
    corpus_file.write_text(
        '{"doc_id":"d1","topic":"t","title":"T","text":"hello world from test doc"}\n',
        encoding="utf-8",
    )
    eval_file.write_text(
        '{"id":"q1","question":"What is here?","expected_answer":"hello","source_doc_ids":["missing"],"query_type":"factual"}\n',
        encoding="utf-8",
    )
    docs = load_corpus(corpus_file)
    with pytest.raises(ValueError, match="unknown doc_ids"):
        load_eval_dataset(eval_file, corpus_docs=docs)


def test_eval_dataset_rejects_unanswerable_with_source_docs(tmp_path: Path) -> None:
    eval_file = tmp_path / "e.jsonl"
    eval_file.write_text(
        '{"id":"q1","question":"Unknown question?","expected_answer":"Refuse.","source_doc_ids":["d1"],"query_type":"unanswerable"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty source_doc_ids"):
        load_eval_dataset(eval_file)
