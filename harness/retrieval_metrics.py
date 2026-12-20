"""Hand-implemented information retrieval metrics for RAG evaluation.

Metrics computed over ranked document ID lists (answerable queries only):

- Hit Rate@k:
      Hit@k(q) = 1 if |R_k(q) ∩ G(q)| > 0 else 0
      HitRate@k = (1 / |Q|) * sum_{q in Q} Hit@k(q)
  where R_k(q) is the top-k retrieved doc IDs and G(q) is the ground-truth set.

- Recall@k (useful for multi-hop questions with |G(q)| > 1):
      Recall@k(q) = |R_k(q) ∩ G(q)| / |G(q)|

- All-Hits@k (strict multi-hop coverage):
      AllHits@k(q) = 1 if G(q) ⊆ R_k(q) else 0

- Mean Reciprocal Rank (MRR):
      RR(q) = 1 / rank_q   (1-indexed position of the first doc in G(q), else 0)
      MRR   = (1 / |Q|) * sum_{q in Q} RR(q)
"""

from __future__ import annotations

from collections.abc import Sequence


def deduplicate_ranked_ids(ranked_ids: Sequence[str]) -> list[str]:
    """Preserve first-seen order when multiple chunks map to the same doc_id."""
    seen: set[str] = set()
    unique: list[str] = []
    for doc_id in ranked_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
    return unique


def hit_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Return 1.0 if at least one relevant doc appears in the top-k, else 0.0."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_ids:
        return 0.0
    relevant = set(relevant_ids)
    top_k = retrieved_ids[:k]
    return 1.0 if any(doc_id in relevant for doc_id in top_k) else 0.0


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Return fraction of relevant docs retrieved inside the top-k."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(relevant & top_k) / len(relevant)


def all_hits_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Return 1.0 if every relevant doc appears inside the top-k, else 0.0."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return 1.0 if relevant.issubset(top_k) else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> float:
    """Return 1 / (1-indexed rank of first relevant doc), or 0.0 if absent."""
    if not relevant_ids:
        return 0.0
    relevant = set(relevant_ids)
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def compute_retrieval_summary(
    pairs: Sequence[tuple[Sequence[str], Sequence[str]]],
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Compute macro-averaged retrieval metrics over (retrieved_ids, relevant_ids).

    Queries with empty ``relevant_ids`` (unanswerable) are excluded from the
    denominator so retrieval metrics reflect answerable queries only.
    """
    answerable = [
        (deduplicate_ranked_ids(ret), list(rel))
        for ret, rel in pairs
        if len(rel) > 0
    ]
    n = len(answerable)
    if n == 0:
        summary = {f"hit_rate@{k}": 0.0 for k in ks}
        summary["mrr"] = 0.0
        summary["recall@5"] = 0.0
        summary["all_hits@5"] = 0.0
        summary["n_queries"] = 0.0
        return summary

    summary = {
        f"hit_rate@{k}": sum(hit_at_k(ret, rel, k) for ret, rel in answerable) / n
        for k in ks
    }
    summary["mrr"] = sum(reciprocal_rank(ret, rel) for ret, rel in answerable) / n
    summary["recall@5"] = sum(recall_at_k(ret, rel, 5) for ret, rel in answerable) / n
    summary["all_hits@5"] = (
        sum(all_hits_at_k(ret, rel, 5) for ret, rel in answerable) / n
    )
    summary["n_queries"] = float(n)
    return summary
