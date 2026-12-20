# rag-eval-harness

A small, reproducible evaluation harness for Retrieval-Augmented Generation (RAG) pipelines.

It measures retrieval quality (Hit Rate@1/3/5 and MRR), grounded faithfulness, answer correctness, and unanswerable refusal behavior on a frozen self-authored corpus of 30 technical passages and 50 paraphrased QA pairs.

By default it runs fully offline using TF-IDF cosine retrieval and a deterministic claim-overlap faithfulness verifier. Pluggable hooks are included for SentenceTransformers retrieval and Ollama / OpenAI-compatible LLM judges.

*(Project scaffold — full results and usage guide coming as milestones land.)*
