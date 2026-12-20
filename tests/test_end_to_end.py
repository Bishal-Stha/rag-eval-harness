"""End-to-end smoke test and random-retriever collapse sanity check."""

import json
from pathlib import Path

from harness.rag import RAGConfig
from harness.run_eval import evaluate_pipeline, main

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus.jsonl"
DATASET = ROOT / "data" / "eval_dataset.jsonl"


def test_random_retriever_collapses_below_tfidf() -> None:
    tfidf_report = evaluate_pipeline(
        CORPUS,
        DATASET,
        RAGConfig(retriever_backend="tfidf", chunk_size=90, overlap=10, refusal_threshold=0.15),
        run_name="test_tfidf",
    )
    random_report = evaluate_pipeline(
        CORPUS,
        DATASET,
        RAGConfig(retriever_backend="random", chunk_size=90, overlap=10, refusal_threshold=0.15, random_seed=42),
        run_name="test_random",
    )

    tfidf_mrr = tfidf_report["metrics"]["retrieval_overall"]["mrr"]
    rand_mrr = random_report["metrics"]["retrieval_overall"]["mrr"]
    assert tfidf_mrr > 0.60
    assert rand_mrr < 0.25
    assert tfidf_mrr - rand_mrr > 0.40


def test_cli_end_to_end_smoke_writes_json_and_txt(tmp_path: Path) -> None:
    out_json = tmp_path / "report.json"
    out_txt = tmp_path / "report.txt"
    rc = main(
        [
            "run",
            "--corpus",
            str(CORPUS),
            "--dataset",
            str(DATASET),
            "--chunk-size",
            "40",
            "--overlap",
            "10",
            "--out-json",
            str(out_json),
            "--out-txt",
            str(out_txt),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    assert out_txt.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["n_docs"] == 30
    assert data["n_eval_items"] == 50
    assert len(data["corpus_sha256"]) == 64
    assert sum(data["failure_taxonomy"].values()) == 50
