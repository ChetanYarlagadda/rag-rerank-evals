# Retrieval evaluation (2026-12-17)

300 questions, one gold chunk each. Embeddings: `BAAI/bge-small-en-v1.5`. Rerankers score the top 30 first-stage candidates.

| Configuration | hit@1 | recall@5 | recall@10 | mrr@10 | ndcg@10 | doc@5 | nDCG@10 95% CI | vs dense (nDCG@10) | median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.453 | 0.760 | 0.833 | 0.573 | 0.636 | 0.873 | 0.592-0.679 | baseline | 25 |
| bm25 | 0.637 | 0.867 | 0.917 | 0.733 | 0.778 | 0.930 | 0.740-0.814 | +0.142 [+0.102, +0.183], p=0.000 | 0 |
| hybrid (RRF) | 0.607 | 0.860 | 0.927 | 0.718 | 0.769 | 0.953 | 0.732-0.806 | +0.133 [+0.105, +0.162], p=0.000 | 26 |
| dense + rerank minilm | 0.663 | 0.863 | 0.897 | 0.750 | 0.786 | 0.950 | 0.748-0.823 | +0.151 [+0.116, +0.187], p=0.000 | 1012 |
| hybrid + rerank minilm | 0.670 | 0.893 | 0.940 | 0.768 | 0.810 | 0.967 | 0.775-0.843 | +0.175 [+0.138, +0.213], p=0.000 | 1032 |
| hybrid + rerank jina-turbo | 0.620 | 0.873 | 0.917 | 0.731 | 0.777 | 0.960 | 0.741-0.813 | +0.141 [+0.103, +0.180], p=0.000 | 1210 |

- `recall@k`: share of questions whose gold chunk is in the top k.
- `doc@5`: share of questions with any top-5 chunk from the gold document (looser).
- Intervals and p-values come from 5,000 bootstrap resamples of the questions; the comparison with dense is paired (same questions).
- Latency is per query on this machine's CPU, models already loaded.
