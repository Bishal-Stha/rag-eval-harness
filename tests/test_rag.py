"""Unit tests for MiniRAG retrieval, refusal handling, and extractive generation."""

from pathlib import Path

from harness.dataset import load_corpus
from harness.rag import REFUSAL_TEXT, MiniRAG, RAGConfig


def _load_docs():
    return load_corpus(Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl")


def test_rag_refuses_when_below_threshold() -> None:
    docs = _load_docs()
    cfg = RAGConfig(refusal_threshold=0.99)
    rag = MiniRAG.from_docs(docs, cfg)
    resp = rag.answer("Completely unrelated underwater basket weaving query")
    assert resp.refused is True
    assert resp.answer == REFUSAL_TEXT


def test_rag_answers_relevant_query_and_grounds_context() -> None:
    docs = _load_docs()
    cfg = RAGConfig(chunk_size=90, overlap=10, refusal_threshold=0.10)
    rag = MiniRAG.from_docs(docs, cfg)
    resp = rag.answer("Why is storing passwords in a JWT payload unsafe?")
    assert resp.refused is False
    assert "api-04" in resp.ranked_doc_ids[:3]
    assert len(resp.answer) > 20


def test_rag_ranks_unique_doc_ids() -> None:
    docs = _load_docs()
    cfg = RAGConfig(chunk_size=35, overlap=10, top_k=5)
    rag = MiniRAG.from_docs(docs, cfg)
    resp = rag.answer("SQL B-tree index leftmost prefix")
    assert len(resp.ranked_doc_ids) == len(set(resp.ranked_doc_ids))
    assert len(resp.ranked_doc_ids) == 5
