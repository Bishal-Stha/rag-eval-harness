# rag-eval-harness

A small, reproducible evaluation harness for Retrieval-Augmented Generation (RAG) pipelines.

It measures retrieval quality (Hit Rate@1/3/5 and MRR), grounded faithfulness, answer correctness, and unanswerable refusal behavior on a frozen self-authored corpus of 30 technical passages and 50 paraphrased QA pairs.

By default it runs fully offline using TF-IDF cosine retrieval and a deterministic claim-overlap faithfulness verifier. Pluggable hooks are included for SentenceTransformers retrieval and Ollama / OpenAI-compatible LLM judges.

## Dataset (Frozen Self-Authored)

- `data/corpus.jsonl` — 30 self-authored, rights-cleared technical passages (5 each for Python, Web APIs, SQL, ML, Git, and Networking; ~82 words/doc).
- `data/eval_dataset.jsonl` — 50 paraphrased QA pairs: 38 factual, 7 multi-hop (2 source docs each), and 5 unanswerable.
- `harness/dataset.py` — Pydantic validation, canonical SHA-256 corpus hashing, and configurable word-window chunking.

## Retrieval Metrics

- `harness/retrieval_metrics.py` — Hand-implemented Hit Rate@1, Hit Rate@3, Hit Rate@5, Recall@5, All-Hits@5 (strict multi-hop coverage), and MRR over deduplicated ranked doc IDs.
- Unit tests in `tests/test_retrieval_metrics.py` and `tests/test_dataset.py` verify exact math on hand-computed toy rankings and dataset validation edge cases.

## Mini RAG & Pluggable Judge

- `harness/rag.py` — TF-IDF cosine retriever (plus seeded random sanity baseline and optional SentenceTransformers hook), grounded extractive answer generator (plus optional Ollama / OpenAI-compatible LLM hook), and score-threshold refusal.
- `harness/judge.py` — Deterministic atomic-claim faithfulness verifier (default, offline) and normalized token F1 + key-fact correctness scorer, plus a pluggable `LLMJudge` backed by `prompts/faithfulness_judge_v1.txt`.

## CLI Runner & Tests

- `harness/run_eval.py` — One-command CLI with `run`, `compare`, and `sanity` modes. Saves structured JSON and plain-text reports plus a primary failure taxonomy.
- `tests/` — 24 pytest unit and integration tests covering retrieval math, dataset validation, claim faithfulness, refusal handling, random-retriever collapse sanity check, and end-to-end CLI smoke test.
