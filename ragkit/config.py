"""Paths and defaults. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("RAGKIT_DATA", ROOT / "data"))
RAW = DATA / "raw"
INDEX = DATA / "index"
EVAL = DATA / "eval"
REPORTS = ROOT / "reports"

CORPUS_URL = "https://docs.python.org/3.13/archives/python-3.13-docs-text.zip"
# Sections of the Python docs that go into the corpus. whatsnew/ and c-api/ are left out:
# changelogs and C signatures are near-duplicates of the pages they describe.
SECTIONS = ("library", "tutorial", "howto", "faq", "reference", "using")

EMBED_MODEL = os.getenv("RAGKIT_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANKERS = {
    "minilm": "Xenova/ms-marco-MiniLM-L-6-v2",
    "jina-turbo": "jinaai/jina-reranker-v1-turbo-en",
}
DEFAULT_RERANKER = os.getenv("RAGKIT_RERANKER", "minilm")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("RAGKIT_LLM", "llama3.2:3b")
NUM_CTX = int(os.getenv("RAGKIT_NUM_CTX", "8192"))

CHUNK_CHARS = 1000      # target chunk size
CANDIDATES = 30         # first-stage depth handed to the reranker
TOP_K = 5               # chunks given to the LLM
COLLECTION = "chunks"
