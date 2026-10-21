# Retrieval evaluation

- Date: 2026-10-20
- Command: `uv run python evaluation/run_eval.py retrieval`
- Corpus: 60 CUAD contracts, 1716 chunks in the index
- Embedding model: all-MiniLM-L6-v2 (Chroma default, ONNX, runs locally); LLM: not used (free, deterministic)
- Method: for each (contract, CUAD category with gold spans), the category's extraction query is searched within that contract (k=5); a hit is a retrieved chunk that overlaps a gold span

| Category | Pairs | Recall@1 | Recall@3 | Recall@5 | Gold spans | Spans in first 3000 chars |
|---|---:|---:|---:|---:|---:|---:|
| Parties | 60 | 0% | 12% | 23% | 286 | 97% |
| Agreement Date | 56 | 9% | 16% | 25% | 56 | 86% |
| Effective Date | 42 | 14% | 31% | 43% | 48 | 71% |
| Expiration Date | 52 | 44% | 73% | 79% | 58 | 33% |
| Renewal Term | 20 | 90% | 95% | 95% | 24 | 21% |
| Notice Period To Terminate Renewal | 11 | 100% | 100% | 100% | 13 | 38% |
| Governing Law | 55 | 44% | 74% | 86% | 56 | 0% |
| Termination For Convenience | 16 | 69% | 88% | 94% | 21 | 10% |
| Exclusivity | 18 | 22% | 61% | 72% | 34 | 29% |
| Non-Compete | 14 | 14% | 86% | 86% | 19 | 16% |
| Cap On Liability | 21 | 62% | 95% | 95% | 41 | 0% |
| Minimum Commitment | 15 | 53% | 87% | 87% | 28 | 18% |
| **Overall** | 380 | 33% | 55% | 62% | 684 | 60% |

Extraction context: contracts of at most 16000 characters are sent in full (17 of 60); for the others the LLM sees the first 3000 characters plus the top 2 chunks of each query (within a character budget): what it can find lies between recall@1 and recall@3, plus the clauses already in the preamble.
