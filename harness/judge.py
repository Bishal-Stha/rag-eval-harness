"""Faithfulness and answer-correctness judges for RAG evaluation.

Default backend: ``DeterministicClaimJudge``
- Splits an answer into atomic claims (sentences / semicolon or coordinating clauses).
- Checks each claim's normalized content-token recall against retrieved context.
- Scores faithfulness = supported_claims / total_claims.
- Scores answer correctness via normalized token F1 + key-fact coverage.

Optional backend: ``LLMJudge``
- Loads ``prompts/faithfulness_judge_v1.txt``.
- Calls an Ollama or OpenAI-compatible endpoint configured via environment variables.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from harness.rag import REFUSAL_TEXT, RetrievedChunk

DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "faithfulness_judge_v1.txt"
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#-]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"\s*;\s*|\s+,\s+(?=(?:whereas|while|and)\b)|\s+\b(?:whereas|however)\b\s*", re.I)


class ClaimCheck(BaseModel):
    """Support verification outcome for a single atomic claim."""

    claim: str
    supported: bool
    overlap_score: float = 0.0


class FaithfulnessResult(BaseModel):
    """Faithfulness score and atomic claim breakdown."""

    score: float = Field(..., ge=0.0, le=1.0)
    supported_claims: int = 0
    total_claims: int = 0
    unsupported_claims: list[str] = Field(default_factory=list)
    claim_details: list[ClaimCheck] = Field(default_factory=list)
    judge_backend: str = "deterministic"


class CorrectnessResult(BaseModel):
    """Answer correctness outcome comparing prediction vs reference."""

    score: float = Field(..., ge=0.0, le=1.0)
    token_f1: float = 0.0
    key_fact_coverage: float | None = None


class JudgeOutput(BaseModel):
    """Combined faithfulness + correctness evaluation for one QA item."""

    faithfulness: FaithfulnessResult
    correctness: CorrectnessResult


def _light_stem(token: str) -> str:
    """Apply minimal suffix normalization so inflections match cleanly."""
    if len(token) <= 3:
        return token
    for suffix in ("ings", "ment", "tion", "ness", "ing", "ies", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def normalize_tokens(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lowercase, strip punctuation, optionally drop stopwords, and lightly stem."""
    raw = [t.lower().strip("-_.,;:!?") for t in _TOKEN_RE.findall(text)]
    tokens: list[str] = []
    for tok in raw:
        if not tok:
            continue
        if drop_stopwords and tok in ENGLISH_STOP_WORDS:
            continue
        if len(tok) == 1 and not tok.isalnum():
            continue
        tokens.append(_light_stem(tok))
    return tokens


def extract_atomic_claims(answer: str) -> list[str]:
    """Decompose an answer string into short, verifiable atomic claim strings."""
    cleaned = answer.strip()
    if not cleaned or cleaned.lower() == REFUSAL_TEXT.lower():
        return []

    claims: list[str] = []
    for sentence in _SENT_SPLIT_RE.split(cleaned):
        sent = sentence.strip().rstrip(".")
        if not sent:
            continue
        # Only split long sentences on explicit contrast/list clause markers.
        if len(sent.split()) >= 14:
            parts = [p.strip(" ,.") for p in _CLAUSE_SPLIT_RE.split(sent)]
            kept = [p for p in parts if len(normalize_tokens(p)) >= 2]
            if kept:
                claims.extend(kept)
                continue
        if len(normalize_tokens(sent)) >= 1:
            claims.append(sent)
    return claims


def check_claim_support(
    claim: str,
    context_text: str,
    support_threshold: float = 0.60,
) -> ClaimCheck:
    """Check whether a claim's content tokens are sufficiently covered by context."""
    claim_tokens = set(normalize_tokens(claim, drop_stopwords=True))
    if not claim_tokens:
        return ClaimCheck(claim=claim, supported=True, overlap_score=1.0)
    context_tokens = set(normalize_tokens(context_text, drop_stopwords=True))
    matched = claim_tokens & context_tokens
    overlap = len(matched) / len(claim_tokens)
    return ClaimCheck(
        claim=claim,
        supported=overlap >= support_threshold,
        overlap_score=round(overlap, 4),
    )


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-tokens F1 between normalized prediction and reference."""
    pred_toks = normalize_tokens(prediction, drop_stopwords=True)
    ref_toks = normalize_tokens(reference, drop_stopwords=True)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    pred_counts = Counter(pred_toks)
    ref_counts = Counter(ref_toks)
    common = sum((pred_counts & ref_counts).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_toks)
    recall = common / len(ref_toks)
    return (2.0 * precision * recall) / (precision + recall)


def compute_key_fact_coverage(prediction: str, key_facts: list[str]) -> float | None:
    """Return fraction of expected key facts present in prediction.

    Each key fact matches if either its lowercased phrase is a substring of the
    lowercased prediction OR all of its normalized content tokens appear.
    """
    if not key_facts:
        return None
    pred_lower = prediction.lower()
    pred_tokens = set(normalize_tokens(prediction, drop_stopwords=True))
    hits = 0
    for fact in key_facts:
        fact_lower = fact.lower().strip()
        if not fact_lower:
            continue
        if fact_lower in pred_lower:
            hits += 1
            continue
        fact_tokens = set(normalize_tokens(fact_lower, drop_stopwords=True))
        if fact_tokens and fact_tokens.issubset(pred_tokens):
            hits += 1
    return hits / len(key_facts)


def score_answer_correctness(
    prediction: str,
    expected_answer: str,
    key_facts: list[str],
    query_type: str,
    refused: bool,
) -> CorrectnessResult:
    """Score correctness with explicit refusal semantics for unanswerable items."""
    if query_type == "unanswerable":
        val = 1.0 if refused else 0.0
        return CorrectnessResult(score=val, token_f1=val, key_fact_coverage=None)

    if refused:
        # False refusal on an answerable question.
        return CorrectnessResult(
            score=0.0,
            token_f1=0.0,
            key_fact_coverage=0.0 if key_facts else None,
        )

    f1 = compute_token_f1(prediction, expected_answer)
    kf = compute_key_fact_coverage(prediction, key_facts)
    if kf is None:
        combined = f1
    else:
        combined = 0.4 * f1 + 0.6 * kf
    return CorrectnessResult(
        score=round(combined, 4),
        token_f1=round(f1, 4),
        key_fact_coverage=round(kf, 4) if kf is not None else None,
    )


class BaseJudge(ABC):
    """Abstract judge interface for evaluating faithfulness & correctness."""

    @abstractmethod
    def evaluate(
        self,
        question: str,
        answer: str,
        expected_answer: str,
        key_facts: list[str],
        query_type: str,
        retrieved_chunks: list[RetrievedChunk],
        refused: bool,
    ) -> JudgeOutput:
        """Evaluate a single RAG response."""


class DeterministicClaimJudge(BaseJudge):
    """Offline deterministic claim-overlap faithfulness and correctness judge."""

    def __init__(self, support_threshold: float = 0.60) -> None:
        self.support_threshold = support_threshold

    def score_faithfulness(
        self,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
        refused: bool = False,
    ) -> FaithfulnessResult:
        if refused or answer.strip().lower() == REFUSAL_TEXT.lower():
            return FaithfulnessResult(
                score=1.0,
                supported_claims=0,
                total_claims=0,
                unsupported_claims=[],
                claim_details=[],
                judge_backend="deterministic",
            )

        claims = extract_atomic_claims(answer)
        if not claims:
            return FaithfulnessResult(
                score=0.0,
                supported_claims=0,
                total_claims=0,
                unsupported_claims=[],
                claim_details=[],
                judge_backend="deterministic",
            )

        context_text = " ".join(c.text for c in retrieved_chunks)
        details = [
            check_claim_support(c, context_text, support_threshold=self.support_threshold)
            for c in claims
        ]
        supported = sum(1 for d in details if d.supported)
        unsupported = [d.claim for d in details if not d.supported]
        return FaithfulnessResult(
            score=round(supported / len(details), 4),
            supported_claims=supported,
            total_claims=len(details),
            unsupported_claims=unsupported,
            claim_details=details,
            judge_backend="deterministic",
        )

    def evaluate(
        self,
        question: str,
        answer: str,
        expected_answer: str,
        key_facts: list[str],
        query_type: str,
        retrieved_chunks: list[RetrievedChunk],
        refused: bool,
    ) -> JudgeOutput:
        del question  # unused in lexical overlap mode
        faith = self.score_faithfulness(answer, retrieved_chunks, refused=refused)
        corr = score_answer_correctness(
            prediction=answer,
            expected_answer=expected_answer,
            key_facts=key_facts,
            query_type=query_type,
            refused=refused,
        )
        return JudgeOutput(faithfulness=faith, correctness=corr)


class LLMJudge(BaseJudge):
    """Pluggable LLM-as-judge using Ollama or an OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        backend: Literal["ollama", "openai_compat"],
        prompt_path: Path | None = None,
    ) -> None:
        self.backend = backend
        self.prompt_path = prompt_path or DEFAULT_PROMPT_PATH
        self.prompt_template = self.prompt_path.read_text(encoding="utf-8")

    def _call_endpoint(self, prompt: str) -> str:
        if self.backend == "ollama":
            base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            model = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
            url = f"{base_url}/api/generate"
            payload = {"model": model, "prompt": prompt, "stream": False, "format": "json"}
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return str(data.get("response", ""))
            except urllib.error.URLError as exc:
                raise RuntimeError(f"Ollama judge call failed ({url}): {exc}") from exc

        base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        api_key = os.environ.get("LLM_API_KEY", "")
        model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        if not api_key:
            raise RuntimeError("LLM_API_KEY must be set for LLMJudge(backend='openai_compat').")
        url = f"{base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data["choices"][0]["message"]["content"])
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI-compatible judge call failed ({url}): {exc}") from exc

    def _parse_faithfulness_json(self, raw: str) -> FaithfulnessResult:
        text = raw.strip()
        # Strip accidental markdown fences if a model emits them.
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
        parsed = json.loads(text)
        claims = parsed.get("claims", [])
        details = [
            ClaimCheck(
                claim=str(c.get("claim", "")),
                supported=bool(c.get("supported", False)),
                overlap_score=1.0 if c.get("supported") else 0.0,
            )
            for c in claims
        ]
        total = int(parsed.get("total_count", len(details)))
        supported = int(parsed.get("supported_count", sum(1 for d in details if d.supported)))
        score = float(parsed.get("faithfulness", (supported / total) if total else 1.0))
        return FaithfulnessResult(
            score=max(0.0, min(1.0, round(score, 4))),
            supported_claims=supported,
            total_claims=total,
            unsupported_claims=[d.claim for d in details if not d.supported],
            claim_details=details,
            judge_backend=self.backend,
        )

    def evaluate(
        self,
        question: str,
        answer: str,
        expected_answer: str,
        key_facts: list[str],
        query_type: str,
        retrieved_chunks: list[RetrievedChunk],
        refused: bool,
    ) -> JudgeOutput:
        if refused or answer.strip().lower() == REFUSAL_TEXT.lower():
            faith = FaithfulnessResult(score=1.0, judge_backend=self.backend)
        else:
            context = "\n\n".join(
                f"[{c.doc_id}] {c.title}: {c.text}" for c in retrieved_chunks
            )
            prompt = (
                self.prompt_template.replace("{question}", question)
                .replace("{context}", context)
                .replace("{answer}", answer)
            )
            raw = self._call_endpoint(prompt)
            faith = self._parse_faithfulness_json(raw)

        corr = score_answer_correctness(
            prediction=answer,
            expected_answer=expected_answer,
            key_facts=key_facts,
            query_type=query_type,
            refused=refused,
        )
        return JudgeOutput(faithfulness=faith, correctness=corr)


def build_judge(backend: str | None = None) -> BaseJudge:
    """Create a judge from explicit argument or JUDGE_BACKEND env var."""
    choice = (backend or os.environ.get("JUDGE_BACKEND", "deterministic")).lower()
    if choice == "deterministic":
        return DeterministicClaimJudge()
    if choice in ("ollama", "openai_compat"):
        return LLMJudge(backend=choice)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported judge backend: {choice}")
