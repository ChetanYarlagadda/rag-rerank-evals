"""Indexing and retrieval: BM25, dense vectors in Qdrant, RRF hybrid, cross-encoder reranking."""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property

import bm25s
import numpy as np
import Stemmer
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from . import config
from .corpus import Chunk, load_chunks

MODES = ("bm25", "dense", "hybrid")
_STEM = Stemmer.Stemmer("english")


def _tok(texts):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_STEM, show_progress=False)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank of d in that list)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def build_index(chunks: list[Chunk], batch_size: int = 64, progress=None) -> None:
    """Embed every chunk into Qdrant (on disk) and build the BM25 index next to it."""
    config.INDEX.mkdir(parents=True, exist_ok=True)
    texts = [c.embed_text for c in chunks]

    bm25 = bm25s.BM25()
    bm25.index(_tok(texts), show_progress=False)
    bm25.save(str(config.INDEX / "bm25"))

    embedder = TextEmbedding(config.EMBED_MODEL)
    vectors = np.zeros((len(texts), embedder.embedding_size), dtype=np.float32)
    for i, vec in enumerate(embedder.embed(texts, batch_size=batch_size)):
        vectors[i] = vec
        if progress and i % batch_size == 0:
            progress(i, len(texts))

    client = QdrantClient(path=str(config.INDEX / "qdrant"))
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)
    client.create_collection(
        config.COLLECTION,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )
    client.upload_collection(
        config.COLLECTION,
        vectors=vectors,
        ids=[c.id for c in chunks],
        payload=[{"doc": c.doc, "section": c.section} for c in chunks],
        batch_size=512,
    )
    client.close()


class Retriever:
    """Loads the indexes once and answers queries in any of the supported configurations."""

    def __init__(self) -> None:
        self.chunks = load_chunks()
        self.bm25_index = bm25s.BM25.load(str(config.INDEX / "bm25"))
        self.client = QdrantClient(path=str(config.INDEX / "qdrant"))
        self._rerankers: dict[str, TextCrossEncoder] = {}

    @cached_property
    def embedder(self) -> TextEmbedding:
        return TextEmbedding(config.EMBED_MODEL)

    def reranker(self, name: str) -> TextCrossEncoder:
        if name not in self._rerankers:
            self._rerankers[name] = TextCrossEncoder(config.RERANKERS[name])
        return self._rerankers[name]

    # --- first stage -------------------------------------------------------------------
    def bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        ids, scores = self.bm25_index.retrieve(_tok([query]), k=min(k, len(self.chunks)),
                                               show_progress=False)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def dense(self, query: str, k: int) -> list[tuple[int, float]]:
        vec = next(iter(self.embedder.query_embed(query)))
        res = self.client.query_points(config.COLLECTION, query=vec.tolist(), limit=k,
                                       with_payload=False)
        return [(int(p.id), float(p.score)) for p in res.points]

    def hybrid(self, query: str, k: int, depth: int = 100) -> list[tuple[int, float]]:
        fused = rrf([[i for i, _ in self.bm25(query, depth)],
                     [i for i, _ in self.dense(query, depth)]])
        return fused[:k]

    # --- full pipeline -----------------------------------------------------------------
    def search(self, query: str, mode: str = "hybrid", k: int = config.TOP_K,
               rerank: str | None = None, candidates: int = config.CANDIDATES) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        first = getattr(self, mode)(query, candidates if rerank else k)
        if rerank:
            texts = [self.chunks[i].embed_text for i, _ in first]
            scores = list(self.reranker(rerank).rerank(query, texts))
            order = np.argsort(scores)[::-1][:k]
            first = [(first[j][0], float(scores[j])) for j in order]
        return [Hit(self.chunks[i], s, r) for r, (i, s) in enumerate(first[:k], start=1)]

    def timed_search(self, query: str, **kw) -> tuple[list[Hit], float]:
        t0 = time.perf_counter()
        hits = self.search(query, **kw)
        return hits, (time.perf_counter() - t0) * 1000
