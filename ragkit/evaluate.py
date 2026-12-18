"""Run every retrieval configuration over the eval set and write a report."""
from __future__ import annotations

import json
import statistics
from datetime import date

from . import config, evalset
from .metrics import bootstrap_ci, paired_bootstrap, per_query, rank_of
from .retrieve import Retriever

# name -> search arguments. The baseline every other row is compared with comes first.
CONFIGS: dict[str, dict] = {
    "dense": {"mode": "dense"},
    "bm25": {"mode": "bm25"},
    "hybrid (RRF)": {"mode": "hybrid"},
    "dense + rerank minilm": {"mode": "dense", "rerank": "minilm"},
    "hybrid + rerank minilm": {"mode": "hybrid", "rerank": "minilm"},
    "hybrid + rerank jina-turbo": {"mode": "hybrid", "rerank": "jina-turbo"},
}
BASELINE = "dense"
HEADLINE = "ndcg@10"


def run(limit: int | None = None, progress=None) -> dict:
    questions = evalset.load()[:limit]
    retriever = Retriever()
    results: dict[str, dict] = {}
    for name, kw in CONFIGS.items():
        rows, latency, doc_hits = [], [], []
        retriever.search("warm up", k=10, **kw)            # load models before timing
        for q in questions:
            hits, ms = retriever.timed_search(q["question"], k=10, **kw)
            rows.append(per_query(rank_of(q["gold_chunk"], [h.chunk.id for h in hits])))
            doc_hits.append(float(any(h.chunk.doc == q["gold_doc"] for h in hits[:5])))
            latency.append(ms)
        results[name] = {"rows": rows, "doc@5": doc_hits, "latency_ms": latency}
        if progress:
            progress(name)

    summary = {}
    base = [r[HEADLINE] for r in results[BASELINE]["rows"]]
    for name, res in results.items():
        metrics = {m: statistics.fmean(r[m] for r in res["rows"]) for m in res["rows"][0]}
        metrics["doc@5"] = statistics.fmean(res["doc@5"])
        head = [r[HEADLINE] for r in res["rows"]]
        entry = {
            "metrics": metrics,
            "ci": bootstrap_ci(head),
            "latency_ms": statistics.median(res["latency_ms"]),
        }
        if name != BASELINE:
            entry["vs_baseline"] = paired_bootstrap(head, base)
        summary[name] = entry
    return {"n": len(questions), "summary": summary,
            "per_query": {n: [r[HEADLINE] for r in res["rows"]] for n, res in results.items()}}


def to_markdown(report: dict) -> str:
    cols = ["hit@1", "recall@5", "recall@10", "mrr@10", "ndcg@10", "doc@5"]
    lines = [
        f"# Retrieval evaluation ({date.today().isoformat()})",
        "",
        f"{report['n']} questions, one gold chunk each. Embeddings: `{config.EMBED_MODEL}`. "
        f"Rerankers score the top {config.CANDIDATES} first-stage candidates.",
        "",
        "| Configuration | " + " | ".join(cols) + " | nDCG@10 95% CI | vs dense (nDCG@10) | median ms |",
        "|---|" + "---:|" * (len(cols) + 3),
    ]
    for name, e in report["summary"].items():
        m = e["metrics"]
        if "vs_baseline" in e:
            d, lo, hi, p = e["vs_baseline"]
            delta = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], p={p:.3f}"
        else:
            delta = "baseline"
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in cols)
                     + f" | {e['ci'][0]:.3f}-{e['ci'][1]:.3f} | {delta} | {e['latency_ms']:.0f} |")
    lines += [
        "",
        "- `recall@k`: share of questions whose gold chunk is in the top k.",
        "- `doc@5`: share of questions with any top-5 chunk from the gold document (looser).",
        "- Intervals and p-values come from 5,000 bootstrap resamples of the questions; the "
        "comparison with dense is paired (same questions).",
        "- Latency is per query on this machine's CPU, models already loaded.",
    ]
    return "\n".join(lines) + "\n"


def write(report: dict) -> None:
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "retrieval_eval.md").write_text(to_markdown(report), encoding="utf-8")
    (config.REPORTS / "retrieval_eval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
