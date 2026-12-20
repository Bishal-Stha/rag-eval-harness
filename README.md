# rag-eval-harness

A small, reproducible evaluation harness for Retrieval-Augmented Generation (RAG) pipelines.

It measures retrieval quality (Hit Rate@1/3/5 and MRR), grounded faithfulness, answer correctness, and unanswerable refusal behavior on a frozen self-authored corpus of 30 technical passages and 50 paraphrased QA pairs.

By default it runs fully offline using TF-IDF cosine retrieval and a deterministic claim-overlap faithfulness verifier. Pluggable hooks are included for SentenceTransformers retrieval and Ollama / OpenAI-compatible LLM judges.

## Dataset (Frozen Self-Authored)

- `data/corpus.jsonl` — 30 self-authored, rights-cleared technical passages (5 each for Python, Web APIs, SQL, ML, Git, and Networking; ~82 words/doc).
- `data/eval_dataset.jsonl` — 50 paraphrased QA pairs: 38 factual, 7 multi-hop (2 source docs each), and 5 unanswerable.
- `harness/dataset.py` — Pydantic validation, canonical SHA-256 corpus hashing, and configurable word-window chunking.
