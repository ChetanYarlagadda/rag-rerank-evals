# RAG over the Python docs, with retrieval evals and reranking

**Does adding a reranker to a RAG system actually improve what the model gets to read, and what does it cost?**
This is a complete retrieval-augmented generation system over the Python 3.13 documentation: vector embeddings in
Qdrant, BM25, hybrid fusion, a cross-encoder reranker, and cited answers from a local LLM. Every retrieval
configuration is scored on the same 300 questions, with confidence intervals.

```
question ─▶ BM25 top 100 ─┐
                          ├─ RRF fusion ─▶ top 30 ─▶ cross-encoder rerank ─▶ top 5 ─▶ LLM answer with [citations]
question ─▶ dense top 100 ┘
```

Everything runs locally on CPU plus Ollama. No API keys.

## Results

300 questions, one gold chunk each, 10,255 chunks in the index. Full table:
[reports/retrieval_eval.md](reports/retrieval_eval.md).

| Configuration | hit@1 | recall@5 | nDCG@10 (95% CI) | vs dense | median latency |
|---|---:|---:|---:|---:|---:|
| Dense only (bge-small) | 0.453 | 0.760 | 0.636 (0.592-0.679) | baseline | 25 ms |
| BM25 only | 0.637 | 0.867 | 0.778 (0.740-0.814) | +0.142 | <1 ms |
| Hybrid (RRF) | 0.607 | 0.860 | 0.769 (0.732-0.806) | +0.133 | 26 ms |
| Dense + rerank (MiniLM) | 0.663 | 0.863 | 0.786 (0.748-0.823) | +0.151 | 1,012 ms |
| **Hybrid + rerank (MiniLM)** | **0.670** | **0.893** | **0.810 (0.775-0.843)** | **+0.175** | 1,032 ms |
| Hybrid + rerank (Jina turbo) | 0.620 | 0.873 | 0.777 (0.741-0.813) | +0.141 | 1,210 ms |

Every difference from dense is significant (paired bootstrap, p < 0.001).

1. **Hybrid retrieval plus the MiniLM reranker is the best configuration.** The right chunk is ranked first for 67%
   of questions and is in the top 5 for 89%, against 45% and 76% for embeddings alone.
2. **BM25 alone beats the embedding model here.** Technical questions name functions, modules and exceptions, and
   exact word match finds those. This is also partly an artefact of the eval set (see Limits).
3. **Reranking is worth more on top of a weak first stage.** It adds +0.15 nDCG to dense retrieval but only +0.04
   to hybrid (0.769 to 0.810), because hybrid already puts the gold chunk in the candidate list more often
   (recall@10 0.927 vs 0.833) and ranks it well.
4. **The reranker choice matters.** Jina turbo scores the same as hybrid with no reranker (0.777 vs 0.769) and
   costs 1.2 s per query. A reranker should be measured, not assumed.
5. **Reranking costs about one second per query on CPU**, 40 times the first stage. Whether +0.04 nDCG is worth
   that depends on the product.

## How it works

| Stage | Choice | File |
|---|---|---|
| Corpus | Python 3.13 docs as text: library, tutorial, howto, faq, reference, using (389 pages) | `ragkit/corpus.py` |
| Chunking | Split on headings, then pack paragraphs to about 1,000 characters. Each chunk keeps its heading path (`library/bisect \| bisect > Searching Sorted Lists`), which is embedded with it | `ragkit/corpus.py` |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions) through fastembed (ONNX, no PyTorch) | `ragkit/retrieve.py` |
| Vector store | Qdrant in local on-disk mode, cosine distance | `ragkit/retrieve.py` |
| Lexical | BM25 with stemming (`bm25s`) | `ragkit/retrieve.py` |
| Fusion | Reciprocal rank fusion of the two top-100 lists | `ragkit/retrieve.py` |
| Reranking | Cross-encoder over the top 30 candidates: `ms-marco-MiniLM-L-6-v2` or `jina-reranker-v1-turbo-en` | `ragkit/retrieve.py` |
| Generation | `llama3.2:3b` through Ollama. It may use only the 5 numbered sources, must cite them, and must refuse when they do not contain the answer | `ragkit/generate.py` |
| Evals | hit@1, recall@5/10, MRR@10, nDCG@10, document-level recall, bootstrap intervals, paired tests, latency | `ragkit/evaluate.py`, `ragkit/metrics.py` |

### The eval set

`ragkit make-evalset` samples prose chunks (at most 2 per page, so big modules do not dominate), and asks the local
LLM to write one question a developer would search for that the chunk answers. The model is told not to reuse the
chunk's wording, and questions that refer to "the passage" are dropped. The chunk the question came from is the
gold label. The 300 questions are in [data/eval/questions.jsonl](data/eval/questions.jsonl) and cover 190 pages.

No setting was tuned on these questions: fusion constant, candidate depth and chunk size were fixed before the
evaluation ran.

## Run it

```powershell
uv venv; uv pip install -r requirements.txt
```

```powershell
.venv\Scripts\python -m ragkit ingest
```

Downloads the docs archive (4 MB) from docs.python.org, chunks it and builds both indexes. Embedding 10k chunks
takes about 10 minutes on a laptop CPU.

```powershell
.venv\Scripts\python -m ragkit ask "How do I keep a list sorted while inserting items?"
```

Prints the retrieved chunks with scores, then the cited answer. Add `--mode dense --rerank none` to compare
configurations on the same question. `search` does the same without the LLM.

```powershell
.venv\Scripts\python -m ragkit eval
```

Scores all six configurations and writes `reports/retrieval_eval.md`. About 25 minutes on CPU, nearly all of it
the three reranked runs.

```powershell
.venv\Scripts\python -m pytest -q
```

## Limits

- **The questions are synthetic.** An LLM wrote each one while looking at its gold chunk, so questions share
  vocabulary with their chunk more than real user questions would. That favours BM25 and probably overstates all
  the scores. The ranking of configurations is more trustworthy than the absolute numbers.
- **One gold chunk per question.** Other chunks can answer the same question and are counted as misses. `doc@5`
  (any chunk from the right page) is the looser view: 0.87 for dense, 0.97 for the best configuration.
- **Only retrieval is evaluated.** Answer quality (faithfulness to the sources, correct refusals) is not scored.
  A spot check of three questions showed cited answers for the two in-corpus ones and a refusal for "What is the
  capital of Australia?". One of the cited answers also included a claim its sources do not clearly support, which
  is what a 3B model does and what an answer-level eval would measure.
- **One embedding model, one chunk size.** Neither was compared against alternatives.
- **Latency is CPU-only.** A GPU would shrink the reranking cost considerably.
