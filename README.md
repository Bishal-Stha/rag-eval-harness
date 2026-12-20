# rag-eval-harness

A small, reproducible evaluation harness for Retrieval-Augmented Generation (RAG) pipelines.

It measures retrieval quality (`Hit Rate@1/3/5`, `MRR`, `Recall@5`, `All-Hits@5`), claim faithfulness, answer correctness, and unanswerable refusal behavior on a frozen, self-authored corpus of 30 technical passages and 50 paraphrased QA pairs.

By default it runs completely offline using scikit-learn TF-IDF cosine retrieval and a **deterministic claim-overlap faithfulness verifier**. Pluggable hooks let you swap in `sentence-transformers` for dense retrieval or an Ollama / OpenAI-compatible endpoint for LLM generation and LLM-as-judge grading.

## What's Inside

- `data/corpus.jsonl` — 30 self-authored, rights-cleared technical passages (5 each for Python, Web APIs, SQL, ML, Git, and Networking; ~82 words/doc). Corpus SHA-256: `124351fbc82e85c21346ed7a7c6c6483ce96d2f82350ff649a5c29ea411aa4c5`.
- `data/eval_dataset.jsonl` — 50 paraphrased QA pairs: 38 `factual`, 7 `multi_hop` (2 source docs each), and 5 `unanswerable`.
- `harness/dataset.py` — Pydantic validation, canonical SHA-256 corpus hashing, and configurable word-window chunking.
- `harness/retrieval_metrics.py` — Hand-implemented Hit Rate@1/3/5, Recall@5, All-Hits@5, and MRR over deduplicated ranked doc IDs.
- `harness/rag.py` — Mini RAG pipeline (TF-IDF retriever, seeded random sanity baseline, optional SentenceTransformers hook, grounded extractive answer generator, optional Ollama/OpenAI hook, and refusal threshold).
- `harness/judge.py` — Atomic claim extraction and deterministic claim-overlap faithfulness verifier (default), token F1 + key-fact coverage correctness scorer, and optional `LLMJudge` using `prompts/faithfulness_judge_v1.txt`.
- `harness/run_eval.py` — One-command CLI with `run`, `compare`, and `sanity` subcommands saving JSON and plain-text reports to `reports/`.
- `tests/` — 24 pytest unit and integration tests covering retrieval math, dataset validation, faithfulness edge cases, refusal behavior, random-retrieval collapse, and end-to-end CLI smoke test.

## Quickstart

```bash
# Install dependencies (or use an existing env with numpy, pandas, scikit-learn, pydantic, pytest)
pip install -r requirements.txt

# Run tests
python -m pytest -v

# Run baseline (chunk_size=40)
python -m harness.run_eval run \
  --chunk-size 40 --overlap 10 --top-k 5 --ngram-max 1 --refusal-threshold 0.16 \
  --run-name baseline_chunk40 \
  --out-json reports/baseline.json --out-txt reports/baseline.txt

# Run controlled experiment (only chunk_size changes: 40 -> 90)
python -m harness.run_eval run \
  --chunk-size 90 --overlap 10 --top-k 5 --ngram-max 1 --refusal-threshold 0.16 \
  --run-name experiment_chunk90 \
  --out-json reports/experiment.json --out-txt reports/experiment.txt

# Compare baseline vs experiment
python -m harness.run_eval compare \
  --baseline reports/baseline.json --experiment reports/experiment.json

# Run random-retriever sanity check (verifies metrics collapse)
python -m harness.run_eval sanity \
  --chunk-size 90 --overlap 10 --top-k 5 --ngram-max 1 --refusal-threshold 0.16 --seed 42 \
  --out-json reports/sanity_random.json --out-txt reports/sanity_random.txt
```

## Controlled Experiment Results

Single variable changed: `chunk_size` from `40` words (90 chunks) to `90` words (30 whole-doc chunks). Everything else (`overlap=10`, `top_k=5`, `ngram_max=1`, `sublinear_tf=True`, `refusal_threshold=0.16`, `retriever=tfidf`, `generator=extractive`, `judge=deterministic`) stayed fixed on the exact same corpus hash.

| Metric | Baseline (`chunk_size=40`) | Experiment (`chunk_size=90`) | Delta | Random Sanity |
|---|---:|---:|---:|---:|
| Chunks indexed | 90 | 30 | -60 | 30 |
| Hit Rate@1 | 0.9556 | 0.9556 | +0.0000 | 0.0222 |
| Hit Rate@3 | 1.0000 | 1.0000 | +0.0000 | 0.0667 |
| Hit Rate@5 | 1.0000 | 1.0000 | +0.0000 | 0.1111 |
| MRR | 0.9778 | 0.9778 | +0.0000 | 0.0519 |
| Recall@5 | 0.9889 | 0.9889 | +0.0000 | 0.1111 |
| Multi-hop All-Hits@5 | 0.8571 | 0.8571 | +0.0000 | 0.0000 |
| Faithfulness (deterministic) | 1.0000 | 1.0000 | +0.0000 | 1.0000 |
| Correctness (0.4 F1 + 0.6 key-facts) | 0.3803 | 0.5447 | **+0.1644** | 0.0420 |
| Token F1 | 0.2551 | 0.3017 | +0.0466 | 0.0357 |
| Key-Fact Coverage | 0.4637 | 0.7067 | **+0.2430** | 0.0463 |
| Unanswerable Recall | 0.6000 (3/5) | 0.8000 (4/5) | **+0.2000** | 0.0000 (0/5) |
| False Refusal Rate | 0.0889 (4/45) | 0.0889 (4/45) | +0.0000 | 0.0000 (0/45) |

### Failure Taxonomy (primary label per item, n=50)

| Outcome | Baseline (`chunk_size=40`) | Experiment (`chunk_size=90`) | Delta | Random Sanity |
|---|---:|---:|---:|---:|
| `ok` | 19 | 37 | **+18** | 2 |
| `retrieval_miss` | 0 | 0 | 0 | 33 |
| `multi_hop_miss` | 0 | 0 | 0 | 7 |
| `refusal_error_missed` | 2 | 1 | -1 | 5 |
| `refusal_error_false` | 4 | 4 | 0 | 0 |
| `faithfulness_error` | 0 | 0 | 0 | 0 |
| `generation_error` | 25 | 8 | **-17** | 3 |

**Key takeaway:** Looking only at retrieval metrics (`Hit@k`, `MRR`) would have missed the regression completely — both chunk sizes achieved identical retrieval rankings. Because the passages are short (~82 words), cutting them into 40-word windows starved the answer generator of neighboring sentences after doc-level deduplication, dropping key-fact coverage from 0.7067 to 0.4637 and passing items from 37/50 to 19/50.

Full JSON and plain-text reports live in `reports/baseline.json`, `reports/baseline.txt`, `reports/experiment.json`, `reports/experiment.txt`, `reports/sanity_random.json`, and `reports/sanity_random.txt`.

## Optional LLM Judge & Dense Retriever

Copy `.env.example` to `.env` (never commit `.env`) and set the backend variables when you want to run with a real LLM or dense embeddings:

- **Ollama judge:** `JUDGE_BACKEND=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.2:3b`, then pass `--judge ollama`.
- **OpenAI-compatible judge:** `JUDGE_BACKEND=openai_compat`, `LLM_BASE_URL=...`, `LLM_API_KEY=...`, `LLM_MODEL=...`, then pass `--judge openai_compat`.
- **Dense retriever:** install `sentence-transformers` and pass `--retriever sentence_transformers`.

## Honest Limitations

- **Self-authored, small dataset:** 30 short technical passages and 50 questions (only 7 multi-hop and 5 unanswerable) is a small sample — useful for catching pipeline regressions and verifying harness math, not for broad benchmark claims.
- **Deterministic scorer vs. LLM/human judge:** The default faithfulness verifier checks normalized content-token recall of atomic claims against retrieved text. It reliably catches fabricated entities or out-of-context terms (tested in `tests/test_judge.py`), but cannot catch subtle semantic contradictions, negations reusing the same words, or fluent paraphrases with low lexical overlap. An LLM-as-judge (`prompts/faithfulness_judge_v1.txt`) plus human spot-checks are needed for real-world grading.
- **Extractive generator faithfulness ceiling:** Because the offline generator copies sentences directly from retrieved chunks, faithfulness is naturally `1.0000` even when the wrong chunk is picked (as seen in the random sanity run where correctness collapses to `0.0420`). Always read faithfulness together with retrieval, correctness, and refusal metrics.
- **Primary-label taxonomy:** Each item receives one primary failure label in priority order (`refusal` -> `retrieval` -> `faithfulness` -> `generation`). In both the baseline and experiment runs, `q-45` (multi-hop) missed its second source doc in top-5, but it was already falsely refused so it is counted under `refusal_error_false` rather than `multi_hop_miss`.

## Project Checks

GitHub Actions (`.github/workflows/ci.yml`) runs the full pytest suite and verifies that `README.md` is the only tracked markdown file on every push and pull request.
