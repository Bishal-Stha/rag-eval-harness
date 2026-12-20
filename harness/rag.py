"""Mini RAG pipeline with TF-IDF retrieval, optional dense/LLM hooks, and refusal."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from harness.dataset import Chunk, CorpusDoc, chunk_documents
from harness.retrieval_metrics import deduplicate_ranked_ids

REFUSAL_TEXT = "I cannot answer this based on the provided documents."

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#.-]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class RAGConfig(BaseModel):
    """Configuration for the mini RAG system under evaluation."""

    retriever_backend: Literal["tfidf", "sentence_transformers", "random"] = "tfidf"
    generator_backend: Literal["extractive", "ollama", "openai_compat"] = "extractive"
    chunk_size: int = Field(default=40, gt=0)
    overlap: int = Field(default=10, ge=0)
    top_k: int = Field(default=5, gt=0)
    ngram_max: int = Field(default=1, ge=1, le=3)
    sublinear_tf: bool = True
    refusal_threshold: float = Field(default=0.16, ge=0.0, le=1.0)
    max_answer_sentences: int = Field(default=3, gt=0)
    random_seed: int = 42
    st_model_name: str = "all-MiniLM-L6-v2"


class RetrievedChunk(BaseModel):
    """A retrieved chunk with its similarity score."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float


class RAGResponse(BaseModel):
    """Structured output of a single RAG query."""

    question: str
    answer: str
    refused: bool
    top_score: float
    retrieved_chunks: list[RetrievedChunk]
    ranked_doc_ids: list[str]


class BaseRetriever(ABC):
    """Abstract retriever interface returning top-k ranked chunks."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to top_k chunks sorted by descending relevance score."""


class TFIDFRetriever(BaseRetriever):
    """Offline lexical retriever using scikit-learn TF-IDF + cosine similarity."""

    def __init__(
        self,
        chunks: list[Chunk],
        ngram_max: int = 1,
        sublinear_tf: bool = True,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build TFIDFRetriever with empty chunk list.")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, ngram_max),
            sublinear_tf=sublinear_tf,
            stop_words="english",
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9_/-]{2,}\b",
        )
        texts = [f"{c.title}. {c.text}" for c in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        # Fetch enough chunks to allow doc-level deduplication downstream.
        order = np.argsort(-scores)
        results: list[RetrievedChunk] = []
        seen_docs: set[str] = set()
        for idx in order:
            chunk = self.chunks[int(idx)]
            if chunk.doc_id in seen_docs:
                continue
            seen_docs.add(chunk.doc_id)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    text=chunk.text,
                    score=float(scores[int(idx)]),
                )
            )
            if len(results) >= top_k:
                break
        return results


class RandomRetriever(BaseRetriever):
    """Seeded random retrieval baseline used to sanity-check evaluation metrics."""

    def __init__(self, chunks: list[Chunk], seed: int = 42) -> None:
        if not chunks:
            raise ValueError("Cannot build RandomRetriever with empty chunk list.")
        self.chunks = chunks
        self.rng = np.random.default_rng(seed)
        # Pre-group unique docs so each doc has one representative chunk.
        self._by_doc: dict[str, Chunk] = {}
        for c in chunks:
            self._by_doc.setdefault(c.doc_id, c)
        self._unique_chunks = list(self._by_doc.values())

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        del query  # intentionally ignored
        indices = self.rng.permutation(len(self._unique_chunks))[:top_k]
        # Give arbitrary random scores in [0, 0.5) so sanity run exercises pipeline.
        scores = sorted(
            (float(s) for s in self.rng.uniform(0.0, 0.5, size=len(indices))),
            reverse=True,
        )
        return [
            RetrievedChunk(
                chunk_id=self._unique_chunks[int(idx)].chunk_id,
                doc_id=self._unique_chunks[int(idx)].doc_id,
                title=self._unique_chunks[int(idx)].title,
                text=self._unique_chunks[int(idx)].text,
                score=score,
            )
            for idx, score in zip(indices, scores)
        ]


class SentenceTransformerRetriever(BaseRetriever):
    """Optional dense retriever backend (requires sentence-transformers installed)."""

    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerRetriever requires the optional "
                "'sentence-transformers' package. Install it separately or "
                "use RETRIEVER_BACKEND=tfidf."
            ) from exc

        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        texts = [f"{c.title}. {c.text}" for c in chunks]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        q_emb = self.model.encode([query], normalize_embeddings=True)
        scores = (self.embeddings @ q_emb[0]).ravel()
        order = np.argsort(-scores)
        results: list[RetrievedChunk] = []
        seen_docs: set[str] = set()
        for idx in order:
            chunk = self.chunks[int(idx)]
            if chunk.doc_id in seen_docs:
                continue
            seen_docs.add(chunk.doc_id)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    text=chunk.text,
                    score=float(scores[int(idx)]),
                )
            )
            if len(results) >= top_k:
                break
        return results


def _content_tokens(text: str) -> set[str]:
    tokens = [t.lower().strip(".,;:!?\"'()") for t in _TOKEN_RE.findall(text)]
    return {t for t in tokens if len(t) > 1 and t not in ENGLISH_STOP_WORDS}


def generate_extractive_answer(
    question: str,
    retrieved: list[RetrievedChunk],
    max_sentences: int = 3,
) -> str:
    """Build a strictly grounded answer by selecting highest-overlap sentences.

    Considers sentences from the top retrieved chunks so multi-hop queries can
    combine facts from more than one document when both are retrieved near the top.
    """
    q_tokens = _content_tokens(question)
    candidates: list[tuple[float, str, str]] = []
    seen_sentences: set[str] = set()

    for chunk in retrieved[:3]:
        for raw_sent in _SENT_SPLIT_RE.split(chunk.text.strip()):
            sent = raw_sent.strip()
            if len(sent.split()) < 4 or sent in seen_sentences:
                continue
            seen_sentences.add(sent)
            s_tokens = _content_tokens(sent)
            overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
            # Combine lexical overlap with chunk similarity score.
            score = 0.65 * overlap + 0.35 * chunk.score
            candidates.append((score, chunk.doc_id, sent))

    if not candidates:
        return REFUSAL_TEXT

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    used_docs: set[str] = set()

    # First pass: prefer one strong sentence from distinct top docs (aids multi-hop).
    for _, doc_id, sent in candidates:
        if doc_id not in used_docs:
            selected.append(sent)
            used_docs.add(doc_id)
            if len(selected) >= max_sentences:
                break

    # Second pass: fill remaining slots by raw score if needed.
    if len(selected) < max_sentences:
        for _, _, sent in candidates:
            if sent not in selected:
                selected.append(sent)
                if len(selected) >= max_sentences:
                    break

    return " ".join(selected)


def _call_llm_generator(
    question: str,
    retrieved: list[RetrievedChunk],
    backend: Literal["ollama", "openai_compat"],
) -> str:
    """Optional remote/local LLM generator using stdlib HTTP (no extra deps)."""
    context = "\n\n".join(f"[{c.doc_id}] {c.title}: {c.text}" for c in retrieved[:4])
    prompt = (
        "Answer the question using ONLY the provided context. "
        f"If the context does not contain the answer, reply exactly: {REFUSAL_TEXT}\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    if backend == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
        url = f"{base_url}/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": False}
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("response", "")).strip() or REFUSAL_TEXT
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama generator request failed ({url}): {exc}") from exc

    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    if not api_key:
        raise RuntimeError("LLM_API_KEY must be set when generator_backend='openai_compat'.")
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip() or REFUSAL_TEXT
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenAI-compatible generator request failed ({url}): {exc}") from exc


def build_retriever(chunks: list[Chunk], config: RAGConfig) -> BaseRetriever:
    """Instantiate the configured retriever backend."""
    if config.retriever_backend == "tfidf":
        return TFIDFRetriever(
            chunks,
            ngram_max=config.ngram_max,
            sublinear_tf=config.sublinear_tf,
        )
    if config.retriever_backend == "random":
        return RandomRetriever(chunks, seed=config.random_seed)
    if config.retriever_backend == "sentence_transformers":
        return SentenceTransformerRetriever(chunks, model_name=config.st_model_name)
    raise ValueError(f"Unsupported retriever_backend: {config.retriever_backend}")


class MiniRAG:
    """Self-contained mini RAG system with configurable retrieval and refusal."""

    def __init__(
        self,
        retriever: BaseRetriever,
        config: RAGConfig,
        n_chunks: int = 0,
    ) -> None:
        self.retriever = retriever
        self.config = config
        self.n_chunks = n_chunks

    @classmethod
    def from_docs(cls, docs: list[CorpusDoc], config: RAGConfig) -> "MiniRAG":
        chunks = chunk_documents(
            docs,
            chunk_size=config.chunk_size,
            overlap=config.overlap,
        )
        retriever = build_retriever(chunks, config)
        return cls(retriever=retriever, config=config, n_chunks=len(chunks))

    def answer(self, question: str) -> RAGResponse:
        retrieved = self.retriever.retrieve(question, top_k=self.config.top_k)
        ranked_doc_ids = deduplicate_ranked_ids([c.doc_id for c in retrieved])
        top_score = retrieved[0].score if retrieved else 0.0

        if not retrieved or top_score < self.config.refusal_threshold:
            return RAGResponse(
                question=question,
                answer=REFUSAL_TEXT,
                refused=True,
                top_score=top_score,
                retrieved_chunks=retrieved,
                ranked_doc_ids=ranked_doc_ids,
            )

        if self.config.generator_backend == "extractive":
            ans = generate_extractive_answer(
                question,
                retrieved,
                max_sentences=self.config.max_answer_sentences,
            )
            refused = ans.strip() == REFUSAL_TEXT
        else:
            ans = _call_llm_generator(
                question,
                retrieved,
                backend=self.config.generator_backend,
            )
            refused = REFUSAL_TEXT.lower() in ans.lower()

        return RAGResponse(
            question=question,
            answer=ans,
            refused=refused,
            top_score=top_score,
            retrieved_chunks=retrieved,
            ranked_doc_ids=ranked_doc_ids,
        )
