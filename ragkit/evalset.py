"""Build the retrieval eval set: questions written by an LLM from sampled chunks.

Each question has exactly one gold chunk, the one it was written from. The model is told
not to reuse the passage's wording, and questions that point at "the passage" are dropped.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from . import config, llm
from .corpus import Chunk

SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "standalone": {"type": "boolean"},
    },
    "required": ["question", "standalone"],
}

PROMPT = """You write test questions for a search engine over the Python documentation.

Passage (from {doc}, section "{section}"):
---
{text}
---

Write ONE question a Python developer would type into a search box, which this passage answers.
Rules:
- Ask about a specific fact, behaviour or how-to found in the passage.
- Phrase it in your own words, the way someone who has NOT read the passage would ask.
- It must make sense on its own: never say "the passage", "this section", "the text" or "above".
- Name the module or function only if a real user would have to.
Set "standalone" to false if the passage is too vague or fragmentary to ask a good question."""

BANNED = re.compile(r"\b(passage|this section|the text|above|according to|excerpt|mentioned)\b", re.I)


def is_prose(chunk: Chunk) -> bool:
    """Keep chunks that are mostly sentences, not code listings, tables or option dumps."""
    t = chunk.text
    if len(t) < 400:
        return False
    letters = sum(ch.isalpha() or ch == " " for ch in t) / len(t)
    return letters > 0.78 and len(re.findall(r"[a-z]\.\s", t)) >= 3


def sample_chunks(chunks: list[Chunk], n: int, seed: int = 13) -> list[Chunk]:
    """Sample prose chunks, at most 2 per document so large modules do not dominate."""
    rng = random.Random(seed)
    pool = [c for c in chunks if is_prose(c)]
    rng.shuffle(pool)
    per_doc: dict[str, int] = {}
    picked: list[Chunk] = []
    for c in pool:
        if per_doc.get(c.doc, 0) < 2:
            picked.append(c)
            per_doc[c.doc] = per_doc.get(c.doc, 0) + 1
        if len(picked) == n:
            break
    return picked


def generate(chunks: list[Chunk], n: int, seed: int = 13, progress=None) -> list[dict]:
    rows: list[dict] = []
    sample = sample_chunks(chunks, int(n * 1.4), seed)     # oversample: some get rejected
    for i, c in enumerate(sample):
        if len(rows) >= n:
            break
        try:
            out = llm.chat_json([{"role": "user", "content": PROMPT.format(
                doc=c.doc, section=c.section, text=c.text)}], SCHEMA, temperature=0.3)
        except Exception:                                  # bad JSON or a dropped request
            continue
        q = (out.get("question") or "").strip()
        if out.get("standalone") and 20 <= len(q) <= 220 and q.endswith("?") and not BANNED.search(q):
            rows.append({"qid": len(rows), "question": q, "gold_chunk": c.id, "gold_doc": c.doc})
        if progress:
            progress(i + 1, len(rows))
    return rows


def save(rows: list[dict], path: Path | None = None) -> Path:
    path = path or config.EVAL / "questions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def load(path: Path | None = None) -> list[dict]:
    path = path or config.EVAL / "questions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
