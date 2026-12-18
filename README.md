<div align="center">

<img src="docs/banner.png" alt="Does a reranker earn its second? A RAG system over the Python docs that measures every retrieval choice on 300 questions." width="100%">

<br><br>

[![CI](https://github.com/ChetanYarlagadda/rag-rerank-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/ChetanYarlagadda/rag-rerank-evals/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-1b1b1f?style=flat-square&logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/vector_store-Qdrant-1b1b1f?style=flat-square)
![Ollama](https://img.shields.io/badge/LLM-Ollama%2C_local-1b1b1f?style=flat-square)
![No API keys](https://img.shields.io/badge/API_keys-none-1b1b1f?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-1b1b1f?style=flat-square)](LICENSE)

**[Results](#results)** · **[How it works](#how-it-works)** · **[Run it](#run-it)** · **[Limits](#limits)**

</div>

## What this is

Ask a question about Python, and this system finds the right passages in the official documentation and writes an
answer that cites them. That is retrieval-augmented generation (RAG).

The part most RAG demos skip is **measuring whether the search step is any good**. This project builds six versions
of the search step, from plain vector embeddings up to hybrid search with a reranker, and scores all six on the same
300 questions. It runs on a laptop with open models. No API keys, no cloud.

<div align="center">
<img src="docs/ask.png" alt="A real question answered with numbered sources and citations" width="92%">
<br>
<sub>A real run. The system retrieves five passages, and the answer cites them by number.</sub>
</div>

## Results

<div align="center">
<img src="docs/results.png" alt="Bar chart of nDCG@10 for six retrieval setups. Hybrid plus MiniLM rerank is best at 0.810; dense only is lowest at 0.636." width="92%">
</div>

**The short version**

- **Hybrid search plus a reranker is the best setup.** It puts the right passage first for 67% of questions and in
  the top five for 89%. Embeddings alone manage 45% and 76%.
- **Plain keyword search beats the embedding model here.** Technical questions name functions and modules, and
  exact word matching finds those.
- **A reranker costs about one second per question on a CPU**, 40 times the search itself. The gain over hybrid
  search without it is small (+0.04). Whether that is worth it depends on the product.
- **Not every reranker helps.** One of the two tested scored no better than having none.

<details>
<summary><b>Full numbers</b></summary>

<br>

300 questions, one correct passage each, 10,255 passages in the index. Complete table with every metric:
[reports/retrieval_eval.md](reports/retrieval_eval.md).

| Setup | Right passage ranked 1st | In top 5 | nDCG@10 (95% CI) | vs dense | Median latency |
|---|---:|---:|---:|---:|---:|
| Dense only (bge-small) | 0.453 | 0.760 | 0.636 (0.592-0.679) | baseline | 25 ms |
| BM25 only | 0.637 | 0.867 | 0.778 (0.740-0.814) | +0.142 | <1 ms |
| Hybrid (RRF) | 0.607 | 0.860 | 0.769 (0.732-0.806) | +0.133 | 26 ms |
| Dense + rerank (MiniLM) | 0.663 | 0.863 | 0.786 (0.748-0.823) | +0.151 | 1,012 ms |
| **Hybrid + rerank (MiniLM)** | **0.670** | **0.893** | **0.810 (0.775-0.843)** | **+0.175** | 1,032 ms |
| Hybrid + rerank (Jina turbo) | 0.620 | 0.873 | 0.777 (0.741-0.813) | +0.141 | 1,210 ms |

Every difference from dense is significant (paired bootstrap over the questions, p < 0.001).

Two more things the numbers show:

- **Reranking is worth more on top of a weak first stage.** It adds +0.15 to dense retrieval but only +0.04 to
  hybrid, because hybrid already gets the right passage into the candidate list more often (recall@10 0.927 vs
  0.833) and ranks it well.
- **BM25's lead is partly an artefact of the question set.** See [Limits](#limits).

</details>

## How it works

```mermaid
flowchart LR
    Q([Question]) --> B[BM25<br>keyword search]
    Q --> D[Dense search<br>bge-small + Qdrant]
    B -- top 100 --> F[RRF fusion]
    D -- top 100 --> F
    F -- top 30 --> R[Cross-encoder<br>reranker]
    R -- top 5 --> L[Local LLM<br>llama3.2:3b]
    L --> A([Answer with citations])
```

| Stage | What it does | Code |
|---|---|---|
| **Corpus** | Python 3.13 docs as text: 389 pages | [`ragkit/corpus.py`](ragkit/corpus.py) |
| **Chunking** | Splits on headings, then packs paragraphs to about 1,000 characters. Each chunk keeps its heading path (`library/bisect \| bisect > Searching Sorted Lists`), which is embedded with it | [`ragkit/corpus.py`](ragkit/corpus.py) |
| **Embeddings** | `BAAI/bge-small-en-v1.5`, 384 dimensions, through fastembed (ONNX, no PyTorch) | [`ragkit/retrieve.py`](ragkit/retrieve.py) |
| **Vector store** | Qdrant in local on-disk mode, cosine distance | [`ragkit/retrieve.py`](ragkit/retrieve.py) |
| **Keyword search** | BM25 with stemming | [`ragkit/retrieve.py`](ragkit/retrieve.py) |
| **Fusion** | Reciprocal rank fusion of the two top-100 lists | [`ragkit/retrieve.py`](ragkit/retrieve.py) |
| **Reranking** | A cross-encoder rescoring the top 30: `ms-marco-MiniLM-L-6-v2` or `jina-reranker-v1-turbo-en` | [`ragkit/retrieve.py`](ragkit/retrieve.py) |
| **Answer** | `llama3.2:3b` through Ollama. It may use only the five numbered sources, must cite them, and must refuse when they do not contain the answer | [`ragkit/generate.py`](ragkit/generate.py) |
| **Evaluation** | hit@1, recall@5/10, MRR@10, nDCG@10, bootstrap intervals, paired tests, latency | [`ragkit/evaluate.py`](ragkit/evaluate.py), [`ragkit/metrics.py`](ragkit/metrics.py) |

<details>
<summary><b>Where the 300 questions come from</b></summary>

<br>

`ragkit make-evalset` samples prose chunks (at most 2 per page, so big modules do not dominate) and asks the local
LLM to write one question a developer would search for that the chunk answers. The model is told not to reuse the
chunk's wording, and questions that refer to "the passage" are dropped. The chunk the question came from is the
correct answer. The questions are in [data/eval/questions.jsonl](data/eval/questions.jsonl) and cover 190 pages.

No setting was tuned on these questions: fusion constant, candidate depth and chunk size were fixed before the
evaluation ran.

</details>

## Run it

Needs Python 3.13, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with `llama3.2:3b` pulled.
Commands are for Windows PowerShell; on macOS or Linux use `.venv/bin/python`.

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

Prints the retrieved passages with scores, then the cited answer. Add `--mode dense --rerank none` to compare
setups on the same question. `search` does the same without the LLM.

```powershell
.venv\Scripts\python -m ragkit eval
```

Scores all six setups and writes `reports/retrieval_eval.md`. About 25 minutes on CPU, nearly all of it the three
reranked runs.

```powershell
.venv\Scripts\python -m pytest -q
```

## Project layout

```
ragkit/
  corpus.py      download, split on headings, chunk
  retrieve.py    BM25, dense, RRF fusion, reranking
  generate.py    cited answers from the local LLM
  evalset.py     builds the 300-question eval set
  evaluate.py    scores the six setups
  metrics.py     ranking metrics and bootstrap statistics
data/eval/       the 300 questions
reports/         evaluation results
tests/           unit tests for chunking, fusion and metrics
```

## Limits

- **The questions are synthetic.** An LLM wrote each one while looking at its correct passage, so questions share
  vocabulary with that passage more than real user questions would. That favours BM25 and probably overstates all
  the scores. The ranking of setups is more trustworthy than the absolute numbers.
- **One correct passage per question.** Other passages can answer the same question and are counted as misses.
  Counting any passage from the right page as a hit gives 0.87 for dense and 0.97 for the best setup.
- **Only retrieval is scored.** Answer quality is not. In the example above the first claim is supported by its
  source; the second ("insert() with a custom sorting key") is not clearly in source 5. That is what a 3B model
  does, and what an answer-level eval would measure.
- **One embedding model, one chunk size.** Neither was compared against alternatives.
- **Latency is CPU-only.** A GPU would shrink the reranking cost considerably.

---

<div align="center">
<sub>Built by <a href="https://chetansaiyarlagadda.com">Chetan Sai Yarlagadda</a> · Part of a set of three:
<a href="https://github.com/ChetanYarlagadda/rag-rerank-evals">RAG with retrieval evals</a> ·
<a href="https://github.com/ChetanYarlagadda/langgraph-plan-parallel-judge">multi-agent pipeline</a> ·
<a href="https://github.com/ChetanYarlagadda/goal-browser-agent">browser agent</a></sub>
</div>
