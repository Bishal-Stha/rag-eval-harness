"""Unit tests for faithfulness, atomic claims, correctness, and LLM judge parsing."""

import pytest

from harness.judge import (
    DEFAULT_PROMPT_PATH,
    DeterministicClaimJudge,
    LLMJudge,
    check_claim_support,
    compute_key_fact_coverage,
    compute_token_f1,
    extract_atomic_claims,
    score_answer_correctness,
)
from harness.rag import REFUSAL_TEXT, RetrievedChunk


def _chunk(text: str, doc_id: str = "d1") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=f"{doc_id}::0", doc_id=doc_id, title="Test", text=text, score=0.7)


def test_extract_atomic_claims_handles_refusal_and_empty() -> None:
    assert extract_atomic_claims("") == []
    assert extract_atomic_claims(REFUSAL_TEXT) == []
    claims = extract_atomic_claims("Python uses yield for generators. They raise StopIteration.")
    assert len(claims) == 2


def test_deterministic_faithfulness_catches_unsupported_claim() -> None:
    ctx = [_chunk("Python generators yield values lazily and raise StopIteration when exhausted.")]
    judge = DeterministicClaimJudge(support_threshold=0.6)

    grounded = judge.score_faithfulness(
        "Python generators yield values lazily. They raise StopIteration when exhausted.",
        ctx,
    )
    assert grounded.score == pytest.approx(1.0)
    assert grounded.unsupported_claims == []

    hallucinated = judge.score_faithfulness(
        "Python generators yield values lazily. They compile directly into Vulkan GPU shaders automatically.",
        ctx,
    )
    assert hallucinated.total_claims == 2
    assert hallucinated.supported_claims == 1
    assert hallucinated.score == pytest.approx(0.5)
    assert len(hallucinated.unsupported_claims) == 1


def test_check_claim_support_empty_claim() -> None:
    res = check_claim_support("the and of", "unrelated context text")
    assert res.supported is True


def test_token_f1_and_key_fact_coverage() -> None:
    assert compute_token_f1("B-tree index logarithmic", "B-tree index logarithmic") == pytest.approx(1.0)
    assert compute_token_f1("", "logarithmic") == pytest.approx(0.0)
    assert compute_token_f1("", "") == pytest.approx(1.0)
    assert compute_key_fact_coverage("Use LEFT JOIN with IS NULL.", ["LEFT JOIN", "IS NULL", "missing"]) == pytest.approx(2.0 / 3.0)
    assert compute_key_fact_coverage("anything", []) is None


def test_correctness_refusal_semantics() -> None:
    # Unanswerable: correct only when refused
    assert score_answer_correctness(REFUSAL_TEXT, REFUSAL_TEXT, [], "unanswerable", True).score == 1.0
    assert score_answer_correctness("Some guess.", REFUSAL_TEXT, [], "unanswerable", False).score == 0.0
    # Factual: false refusal scores 0
    assert score_answer_correctness(REFUSAL_TEXT, "401 means missing auth.", ["401"], "factual", True).score == 0.0


def test_llm_judge_prompt_template_exists_and_parses_json() -> None:
    assert DEFAULT_PROMPT_PATH.exists()
    text = DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")
    assert "{question}" in text and "{context}" in text and "{answer}" in text

    judge = LLMJudge(backend="ollama")
    parsed = judge._parse_faithfulness_json(
        '```json\n{"claims":[{"claim":"A","supported":true},{"claim":"B","supported":false}],"supported_count":1,"total_count":2,"faithfulness":0.5}\n```'
    )
    assert parsed.score == pytest.approx(0.5)
    assert parsed.supported_claims == 1
    assert parsed.unsupported_claims == ["B"]
