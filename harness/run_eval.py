"""One-command CLI runner for RAG evaluation, comparison, and sanity checks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.dataset import (
    compute_corpus_hash,
    compute_file_hash,
    load_corpus,
    load_eval_dataset,
)
from harness.judge import build_judge
from harness.rag import MiniRAG, RAGConfig
from harness.retrieval_metrics import (
    all_hits_at_k,
    compute_retrieval_summary,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)

DEFAULT_CORPUS = Path("data/corpus.jsonl")
DEFAULT_DATASET = Path("data/eval_dataset.jsonl")

MANUAL_VALIDATION_NOTE = (
    "Default judge uses a deterministic claim-overlap faithfulness verifier and "
    "token-F1 + key-fact coverage for correctness. It reliably flags fabricated "
    "entities or out-of-context terms, but cannot detect subtle semantic "
    "contradictions, negated claims that reuse context vocabulary, or fluent "
    "paraphrases without lexical overlap. Use --judge ollama or --judge "
    "openai_compat (with prompts/faithfulness_judge_v1.txt) and human spot-checks "
    "for production-grade evaluation."
)

CORRECTNESS_PASS_THRESHOLD = 0.45
FAITHFULNESS_PASS_THRESHOLD = 0.80


def classify_failure(
    query_type: str,
    refused: bool,
    source_doc_ids: list[str],
    ranked_doc_ids: list[str],
    faithfulness_score: float,
    correctness_score: float,
) -> str:
    """Assign a single mutually-exclusive primary outcome label for an item."""
    if query_type == "unanswerable":
        return "ok" if refused else "refusal_error_missed"

    if refused:
        return "refusal_error_false"

    top5 = set(ranked_doc_ids[:5])
    missing = [d for d in source_doc_ids if d not in top5]
    if missing:
        return "multi_hop_miss" if query_type == "multi_hop" else "retrieval_miss"

    if faithfulness_score < FAITHFULNESS_PASS_THRESHOLD:
        return "faithfulness_error"

    if correctness_score < CORRECTNESS_PASS_THRESHOLD:
        return "generation_error"

    return "ok"


def evaluate_pipeline(
    corpus_path: Path,
    dataset_path: Path,
    config: RAGConfig,
    judge_backend: str = "deterministic",
    run_name: str = "eval",
) -> dict[str, Any]:
    """Run full evaluation and return a JSON-serializable report dictionary."""
    docs = load_corpus(corpus_path)
    items = load_eval_dataset(dataset_path, corpus_docs=docs)
    corpus_hash = compute_corpus_hash(docs)
    eval_hash = compute_file_hash(dataset_path)

    rag = MiniRAG.from_docs(docs, config)
    judge = build_judge(judge_backend)

    item_results: list[dict[str, Any]] = []
    retrieval_pairs_all: list[tuple[list[str], list[str]]] = []
    retrieval_pairs_factual: list[tuple[list[str], list[str]]] = []
    retrieval_pairs_multi: list[tuple[list[str], list[str]]] = []

    answerable_faithfulness: list[float] = []
    answerable_correctness: list[float] = []
    answerable_f1: list[float] = []
    answerable_kf: list[float] = []

    unans_total = 0
    unans_refused = 0
    ans_total = 0
    ans_false_refused = 0

    for item in items:
        resp = rag.answer(item.question)
        judged = judge.evaluate(
            question=item.question,
            answer=resp.answer,
            expected_answer=item.expected_answer,
            key_facts=item.key_facts,
            query_type=item.query_type,
            retrieved_chunks=resp.retrieved_chunks,
            refused=resp.refused,
        )

        outcome = classify_failure(
            query_type=item.query_type,
            refused=resp.refused,
            source_doc_ids=item.source_doc_ids,
            ranked_doc_ids=resp.ranked_doc_ids,
            faithfulness_score=judged.faithfulness.score,
            correctness_score=judged.correctness.score,
        )

        retrieval_pairs_all.append((resp.ranked_doc_ids, item.source_doc_ids))
        if item.query_type == "factual":
            retrieval_pairs_factual.append((resp.ranked_doc_ids, item.source_doc_ids))
            ans_total += 1
            if resp.refused:
                ans_false_refused += 1
            answerable_faithfulness.append(judged.faithfulness.score)
            answerable_correctness.append(judged.correctness.score)
            answerable_f1.append(judged.correctness.token_f1)
            if judged.correctness.key_fact_coverage is not None:
                answerable_kf.append(judged.correctness.key_fact_coverage)
        elif item.query_type == "multi_hop":
            retrieval_pairs_multi.append((resp.ranked_doc_ids, item.source_doc_ids))
            ans_total += 1
            if resp.refused:
                ans_false_refused += 1
            answerable_faithfulness.append(judged.faithfulness.score)
            answerable_correctness.append(judged.correctness.score)
            answerable_f1.append(judged.correctness.token_f1)
            if judged.correctness.key_fact_coverage is not None:
                answerable_kf.append(judged.correctness.key_fact_coverage)
        else:
            unans_total += 1
            if resp.refused:
                unans_refused += 1

        item_results.append(
            {
                "id": item.id,
                "query_type": item.query_type,
                "question": item.question,
                "source_doc_ids": item.source_doc_ids,
                "ranked_doc_ids": resp.ranked_doc_ids,
                "top_score": round(resp.top_score, 4),
                "refused": resp.refused,
                "hit@1": hit_at_k(resp.ranked_doc_ids, item.source_doc_ids, 1)
                if item.source_doc_ids
                else None,
                "hit@3": hit_at_k(resp.ranked_doc_ids, item.source_doc_ids, 3)
                if item.source_doc_ids
                else None,
                "hit@5": hit_at_k(resp.ranked_doc_ids, item.source_doc_ids, 5)
                if item.source_doc_ids
                else None,
                "all_hits@5": all_hits_at_k(resp.ranked_doc_ids, item.source_doc_ids, 5)
                if item.source_doc_ids
                else None,
                "recall@5": recall_at_k(resp.ranked_doc_ids, item.source_doc_ids, 5)
                if item.source_doc_ids
                else None,
                "rr": round(reciprocal_rank(resp.ranked_doc_ids, item.source_doc_ids), 4)
                if item.source_doc_ids
                else None,
                "faithfulness": judged.faithfulness.score,
                "unsupported_claims": judged.faithfulness.unsupported_claims,
                "correctness": judged.correctness.score,
                "token_f1": judged.correctness.token_f1,
                "key_fact_coverage": judged.correctness.key_fact_coverage,
                "outcome": outcome,
                "answer": resp.answer,
            }
        )

    taxonomy_counts = Counter(r["outcome"] for r in item_results)
    mean = lambda vals: round(sum(vals) / len(vals), 4) if vals else 0.0
    total_refused = unans_refused + ans_false_refused

    retrieval_overall = {
        k: round(v, 4) for k, v in compute_retrieval_summary(retrieval_pairs_all).items()
    }
    retrieval_factual = {
        k: round(v, 4)
        for k, v in compute_retrieval_summary(retrieval_pairs_factual).items()
    }
    retrieval_multi = {
        k: round(v, 4)
        for k, v in compute_retrieval_summary(retrieval_pairs_multi).items()
    }

    report: dict[str, Any] = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_hash,
        "n_docs": len(docs),
        "n_chunks": rag.n_chunks,
        "dataset_path": str(dataset_path),
        "dataset_sha256": eval_hash,
        "n_eval_items": len(items),
        "judge_backend": judge_backend,
        "config": config.model_dump(),
        "metrics": {
            "retrieval_overall": retrieval_overall,
            "retrieval_factual": retrieval_factual,
            "retrieval_multi_hop": retrieval_multi,
            "generation_answerable": {
                "faithfulness_mean": mean(answerable_faithfulness),
                "correctness_mean": mean(answerable_correctness),
                "token_f1_mean": mean(answerable_f1),
                "key_fact_coverage_mean": mean(answerable_kf),
            },
            "refusal": {
                "unanswerable_total": unans_total,
                "unanswerable_refused": unans_refused,
                "unanswerable_recall": round(unans_refused / unans_total, 4)
                if unans_total
                else 0.0,
                "answerable_total": ans_total,
                "answerable_false_refusals": ans_false_refused,
                "false_refusal_rate": round(ans_false_refused / ans_total, 4)
                if ans_total
                else 0.0,
                "refusal_precision": round(unans_refused / total_refused, 4)
                if total_refused
                else 0.0,
            },
        },
        "failure_taxonomy": {
            key: int(taxonomy_counts.get(key, 0))
            for key in (
                "ok",
                "retrieval_miss",
                "multi_hop_miss",
                "refusal_error_missed",
                "refusal_error_false",
                "faithfulness_error",
                "generation_error",
            )
        },
        "manual_validation_note": MANUAL_VALIDATION_NOTE,
        "items": item_results,
    }
    return report


def format_report_text(report: dict[str, Any]) -> str:
    """Format an evaluation report dictionary into clean plain text."""
    cfg = report["config"]
    ret = report["metrics"]["retrieval_overall"]
    ret_f = report["metrics"]["retrieval_factual"]
    ret_m = report["metrics"]["retrieval_multi_hop"]
    gen = report["metrics"]["generation_answerable"]
    ref = report["metrics"]["refusal"]
    tax = report["failure_taxonomy"]

    lines = [
        f"RAG EVAL REPORT: {report['run_name']}",
        "=" * 60,
        f"Timestamp (UTC) : {report['timestamp_utc']}",
        f"Corpus SHA-256  : {report['corpus_sha256']}",
        f"Docs / Chunks   : {report['n_docs']} docs / {report['n_chunks']} chunks",
        f"Eval items      : {report['n_eval_items']} "
        f"({int(ret_f['n_queries'])} factual, {int(ret_m['n_queries'])} multi_hop, "
        f"{ref['unanswerable_total']} unanswerable)",
        f"Judge backend   : {report['judge_backend']}",
        "",
        "Config:",
        f"  retriever={cfg['retriever_backend']}  generator={cfg['generator_backend']}",
        f"  chunk_size={cfg['chunk_size']}  overlap={cfg['overlap']}  top_k={cfg['top_k']}",
        f"  ngram_max={cfg['ngram_max']}  sublinear_tf={cfg['sublinear_tf']}  "
        f"refusal_threshold={cfg['refusal_threshold']}",
        "",
        "Retrieval Metrics (answerable, n={})".format(int(ret["n_queries"])),
        f"  Hit Rate@1      : {ret['hit_rate@1']:.4f}",
        f"  Hit Rate@3      : {ret['hit_rate@3']:.4f}",
        f"  Hit Rate@5      : {ret['hit_rate@5']:.4f}",
        f"  MRR             : {ret['mrr']:.4f}",
        f"  Recall@5        : {ret['recall@5']:.4f}",
        f"  All-Hits@5      : {ret['all_hits@5']:.4f}",
        "",
        "Retrieval Breakdown:",
        f"  Factual (n={int(ret_f['n_queries']):2d})   : Hit@1={ret_f['hit_rate@1']:.4f}  "
        f"Hit@3={ret_f['hit_rate@3']:.4f}  Hit@5={ret_f['hit_rate@5']:.4f}  MRR={ret_f['mrr']:.4f}",
        f"  Multi-hop (n={int(ret_m['n_queries']):2d}) : Hit@1={ret_m['hit_rate@1']:.4f}  "
        f"Hit@3={ret_m['hit_rate@3']:.4f}  All-Hits@5={ret_m['all_hits@5']:.4f}  "
        f"Recall@5={ret_m['recall@5']:.4f}  MRR={ret_m['mrr']:.4f}",
        "",
        "Generation Metrics (answerable):",
        f"  Faithfulness    : {gen['faithfulness_mean']:.4f}",
        f"  Correctness     : {gen['correctness_mean']:.4f}",
        f"  Token F1        : {gen['token_f1_mean']:.4f}",
        f"  Key-Fact Cov.   : {gen['key_fact_coverage_mean']:.4f}",
        "",
        "Refusal Metrics:",
        f"  Unanswerable caught : {ref['unanswerable_refused']}/{ref['unanswerable_total']} "
        f"({ref['unanswerable_recall']:.4f})",
        f"  False refusals      : {ref['answerable_false_refusals']}/{ref['answerable_total']} "
        f"({ref['false_refusal_rate']:.4f})",
        f"  Refusal precision   : {ref['refusal_precision']:.4f}",
        "",
        "Failure Taxonomy (primary label per item):",
    ]
    for label, count in tax.items():
        lines.append(f"  {label:<22}: {count}")

    failed = [r for r in report["items"] if r["outcome"] != "ok"]
    if failed:
        lines.append("")
        lines.append(f"Non-passing items ({len(failed)}):")
        for r in failed:
            lines.append(
                f"  - {r['id']} [{r['query_type']}] -> {r['outcome']} "
                f"(gold={r['source_doc_ids']}, top5={r['ranked_doc_ids']}, "
                f"score={r['top_score']:.3f}, corr={r['correctness']:.3f})"
            )

    lines.extend(["", "Note:", f"  {report['manual_validation_note']}", ""])
    return "\n".join(lines)


def format_comparison_text(base: dict[str, Any], exp: dict[str, Any]) -> str:
    """Format a side-by-side before/after comparison of two JSON reports."""
    diffs = [
        f"{k}: {base['config'].get(k)} -> {exp['config'].get(k)}"
        for k in sorted(set(base["config"]) | set(exp["config"]))
        if base["config"].get(k) != exp["config"].get(k)
    ]

    rows = [
        (
            "Hit Rate@1",
            base["metrics"]["retrieval_overall"]["hit_rate@1"],
            exp["metrics"]["retrieval_overall"]["hit_rate@1"],
        ),
        (
            "Hit Rate@3",
            base["metrics"]["retrieval_overall"]["hit_rate@3"],
            exp["metrics"]["retrieval_overall"]["hit_rate@3"],
        ),
        (
            "Hit Rate@5",
            base["metrics"]["retrieval_overall"]["hit_rate@5"],
            exp["metrics"]["retrieval_overall"]["hit_rate@5"],
        ),
        (
            "MRR",
            base["metrics"]["retrieval_overall"]["mrr"],
            exp["metrics"]["retrieval_overall"]["mrr"],
        ),
        (
            "Recall@5",
            base["metrics"]["retrieval_overall"]["recall@5"],
            exp["metrics"]["retrieval_overall"]["recall@5"],
        ),
        (
            "All-Hits@5",
            base["metrics"]["retrieval_overall"]["all_hits@5"],
            exp["metrics"]["retrieval_overall"]["all_hits@5"],
        ),
        (
            "Multi-hop All-Hits@5",
            base["metrics"]["retrieval_multi_hop"]["all_hits@5"],
            exp["metrics"]["retrieval_multi_hop"]["all_hits@5"],
        ),
        (
            "Faithfulness",
            base["metrics"]["generation_answerable"]["faithfulness_mean"],
            exp["metrics"]["generation_answerable"]["faithfulness_mean"],
        ),
        (
            "Correctness",
            base["metrics"]["generation_answerable"]["correctness_mean"],
            exp["metrics"]["generation_answerable"]["correctness_mean"],
        ),
        (
            "Unanswerable Recall",
            base["metrics"]["refusal"]["unanswerable_recall"],
            exp["metrics"]["refusal"]["unanswerable_recall"],
        ),
        (
            "False Refusal Rate",
            base["metrics"]["refusal"]["false_refusal_rate"],
            exp["metrics"]["refusal"]["false_refusal_rate"],
        ),
    ]

    lines = [
        "EXPERIMENT COMPARISON",
        "=" * 64,
        f"Baseline   : {base['run_name']} ({base['n_chunks']} chunks)",
        f"Experiment : {exp['run_name']} ({exp['n_chunks']} chunks)",
        f"Corpus match: {base['corpus_sha256'] == exp['corpus_sha256']}",
        "Config diffs: " + (", ".join(diffs) if diffs else "none"),
        "",
        f"{'Metric':<24} {'Baseline':>10} {'Experiment':>12} {'Delta':>10}",
        "-" * 64,
    ]
    for name, b_val, e_val in rows:
        lines.append(f"{name:<24} {b_val:>10.4f} {e_val:>12.4f} {e_val - b_val:>+10.4f}")

    lines.append("")
    lines.append("Failure Taxonomy Shift:")
    for key in base["failure_taxonomy"]:
        b_c = base["failure_taxonomy"][key]
        e_c = exp["failure_taxonomy"][key]
        lines.append(f"  {key:<22} {b_c:>4} -> {e_c:<4} ({e_c - b_c:+d})")
    lines.append("")
    return "\n".join(lines)


def _write_outputs(report: dict[str, Any], out_json: Path, out_txt: Path | None) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = format_report_text(report)
    if out_txt is not None:
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_text(text, encoding="utf-8")
    print(text)


def _add_rag_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--retriever",
        choices=["tfidf", "sentence_transformers", "random"],
        default="tfidf",
    )
    parser.add_argument(
        "--generator",
        choices=["extractive", "ollama", "openai_compat"],
        default="extractive",
    )
    parser.add_argument("--judge", choices=["deterministic", "ollama", "openai_compat"], default="deterministic")
    parser.add_argument("--chunk-size", type=int, default=40)
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ngram-max", type=int, default=1)
    parser.add_argument("--no-sublinear-tf", action="store_true")
    parser.add_argument("--refusal-threshold", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="eval")
    parser.add_argument("--out-json", type=Path, default=Path("reports/eval.json"))
    parser.add_argument("--out-txt", type=Path, default=Path("reports/eval.txt"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-eval",
        description="Reproducible RAG evaluation harness CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Evaluate a RAG configuration and save JSON/TXT reports.")
    _add_rag_args(p_run)

    p_sanity = sub.add_parser(
        "sanity",
        help="Run a seeded random-retriever baseline to verify metrics collapse.",
    )
    _add_rag_args(p_sanity)
    p_sanity.set_defaults(
        retriever="random",
        run_name="sanity_random",
        out_json=Path("reports/sanity_random.json"),
        out_txt=Path("reports/sanity_random.txt"),
    )

    p_cmp = sub.add_parser("compare", help="Compare baseline and experiment JSON reports.")
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--experiment", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "compare":
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        exp = json.loads(args.experiment.read_text(encoding="utf-8"))
        print(format_comparison_text(base, exp))
        return 0

    cfg = RAGConfig(
        retriever_backend=args.retriever,
        generator_backend=args.generator,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        top_k=args.top_k,
        ngram_max=args.ngram_max,
        sublinear_tf=not args.no_sublinear_tf,
        refusal_threshold=args.refusal_threshold,
        random_seed=args.seed,
    )
    report = evaluate_pipeline(
        corpus_path=args.corpus,
        dataset_path=args.dataset,
        config=cfg,
        judge_backend=args.judge,
        run_name=args.run_name,
    )
    _write_outputs(report, args.out_json, args.out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
