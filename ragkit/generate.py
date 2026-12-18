"""Answer a question from retrieved chunks, with numbered citations."""
from __future__ import annotations

from typing import Iterator

from . import llm
from .retrieve import Hit

SYSTEM = """You answer questions about Python using ONLY the numbered sources you are given.
- Cite the source of every claim with its number in square brackets, like [2].
- If the sources do not contain the answer, reply exactly: "I can't answer that from the indexed docs."
- Be concise. Use a short code example only if a source contains one."""


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    sources = "\n\n".join(
        f"[{h.rank}] {h.chunk.doc} | {h.chunk.section}\n{h.chunk.text}" for h in hits)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            f"Sources:\n\n{sources}\n\nQuestion: {question}\n\n"
            "Answer from the sources only. After each sentence put the number of the source "
            "it came from in square brackets, for example: Use insort() to insert in order [1].")},
    ]


def answer(question: str, hits: list[Hit]) -> Iterator[str]:
    return llm.stream(build_messages(question, hits))
