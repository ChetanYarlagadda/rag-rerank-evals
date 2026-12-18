"""Command line: python -m ragkit {ingest,search,ask,make-evalset,eval}"""
from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.table import Table

from . import config, corpus

console = Console()


def cmd_ingest(args) -> None:
    from .retrieve import build_index
    console.print(f"Fetching corpus from {config.CORPUS_URL}")
    corpus.fetch(force=args.force)
    chunks = corpus.build_chunks()
    corpus.save_chunks(chunks)
    console.print(f"{len(chunks)} chunks from {len({c.doc for c in chunks})} documents. Embedding...")
    with console.status("") as status:
        build_index(chunks, progress=lambda i, n: status.update(f"embedded {i}/{n}"))
    console.print(f"Index written to {config.INDEX}")


def _add_search_args(p) -> None:
    p.add_argument("question")
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    p.add_argument("--rerank", choices=[*config.RERANKERS, "none"], default=config.DEFAULT_RERANKER)
    p.add_argument("-k", type=int, default=config.TOP_K)


def _search(args):
    from .retrieve import Retriever
    rerank = None if args.rerank == "none" else args.rerank
    hits, ms = Retriever().timed_search(args.question, mode=args.mode, k=args.k, rerank=rerank)
    table = Table(title=f"{args.mode}" + (f" + rerank {rerank}" if rerank else "") + f"  ({ms:.0f} ms)")
    for col in ("#", "score", "document", "section", "text"):
        table.add_column(col, overflow="fold")
    for h in hits:
        table.add_row(str(h.rank), f"{h.score:.3f}", h.chunk.doc, h.chunk.section[-60:],
                      " ".join(h.chunk.text.split())[:140])
    console.print(table)
    return hits


def cmd_search(args) -> None:
    _search(args)


def cmd_ask(args) -> None:
    from .generate import answer
    hits = _search(args)
    console.print()
    for piece in answer(args.question, hits):
        console.print(piece, end="", markup=False, highlight=False)
    console.print()


def cmd_make_evalset(args) -> None:
    from . import evalset
    chunks = corpus.load_chunks()
    with console.status("") as status:
        rows = evalset.generate(chunks, args.n, args.seed,
                                progress=lambda seen, kept: status.update(f"{kept} kept of {seen} tried"))
    path = evalset.save(rows)
    console.print(f"{len(rows)} questions written to {path}")


def cmd_eval(args) -> None:
    from . import evaluate
    report = evaluate.run(args.limit, progress=lambda name: console.print(f"done: {name}"))
    evaluate.write(report)
    console.print(evaluate.to_markdown(report), markup=False)
    console.print(f"Saved to {config.REPORTS / 'retrieval_eval.md'}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="ragkit", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="download the corpus, chunk it, build both indexes")
    p.add_argument("--force", action="store_true", help="download again")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("search", help="show the retrieved chunks for a question")
    _add_search_args(p)
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("ask", help="retrieve, then answer with citations")
    _add_search_args(p)
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("make-evalset", help="write eval questions with the local LLM")
    p.add_argument("-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(fn=cmd_make_evalset)

    p = sub.add_parser("eval", help="score every retrieval configuration")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(fn=cmd_eval)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
