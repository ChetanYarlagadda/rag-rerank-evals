"""Tests for the parts that need no model and no index."""
import math

from ragkit.corpus import pack, split_sections
from ragkit.metrics import bootstrap_ci, paired_bootstrap, per_query, rank_of
from ragkit.retrieve import rrf

DOC = """Title
*****

Intro paragraph.

First Section
=============

Body one.

Sub Part
--------

Body two.

Second Section
==============

Body three.
"""


def test_split_sections_tracks_heading_path():
    got = dict(split_sections(DOC))
    assert got["Title"] == "Intro paragraph."
    assert got["Title > First Section"] == "Body one."
    assert got["Title > First Section > Sub Part"] == "Body two."
    assert got["Title > Second Section"] == "Body three."     # sibling resets the path


def test_pack_respects_limit_and_keeps_paragraphs_whole():
    paras = [f"paragraph {i} " + "x" * 300 for i in range(6)]
    pieces = pack("\n\n".join(paras), limit=700)
    assert all(len(p) <= 700 for p in pieces)
    assert "\n\n".join(pieces).count("paragraph") == 6
    for para in paras:
        assert any(para in p for p in pieces)


def test_pack_cuts_a_single_oversized_paragraph():
    pieces = pack("\n".join(["line " + "y" * 95] * 40), limit=1000)
    assert len(pieces) > 1 and max(len(p) for p in pieces) <= 1500


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 9]])
    ids = [i for i, _ in fused]
    assert ids[0] == 1                      # rank 1 and rank 2
    assert ids[1] == 3                      # rank 3 and rank 1
    assert set(ids) == {1, 2, 3, 9}
    assert math.isclose(fused[0][1], 1 / 61 + 1 / 62)


def test_per_query_metrics():
    assert rank_of(7, [3, 7, 9]) == 2 and rank_of(7, [1, 2]) is None
    m = per_query(2)
    assert m["hit@1"] == 0 and m["recall@5"] == 1 and m["mrr@10"] == 0.5
    assert math.isclose(m["ndcg@10"], 1 / math.log2(3))
    assert per_query(1)["ndcg@10"] == 1.0
    assert set(per_query(None).values()) == {0.0}
    assert per_query(11)["recall@10"] == 0 and per_query(11)["ndcg@10"] == 0


def test_bootstrap_statistics():
    lo, hi = bootstrap_ci([1, 0] * 100)
    assert lo < 0.5 < hi
    d, lo, hi, p = paired_bootstrap([1.0] * 50, [0.0] * 50)
    assert d == 1 and lo == hi == 1 and p == 0
    d, lo, hi, p = paired_bootstrap([1, 0] * 50, [0, 1] * 50)
    assert abs(d) < 1e-9 and lo < 0 < hi and p > 0.5
