"""Download the Python docs (plain text) and cut them into heading-aware chunks."""
from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from . import config

UNDERLINE = re.compile(r"^([=\-*^~\"#])\1{2,}\s*$")


@dataclass
class Chunk:
    id: int
    doc: str        # e.g. "library/bisect"
    section: str    # nearest heading path, e.g. "bisect > Searching Sorted Lists"
    text: str

    @property
    def embed_text(self) -> str:
        """Text that is embedded and indexed: the heading path gives a short chunk its context."""
        return f"{self.doc} | {self.section}\n{self.text}"


def fetch(force: bool = False) -> Path:
    """Download and unpack the docs archive into data/raw. Returns the folder of .txt files."""
    out = config.RAW
    if out.exists() and any(out.rglob("*.txt")) and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    resp = httpx.get(config.CORPUS_URL, follow_redirects=True, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for name in zf.namelist():
            parts = Path(name).parts[1:]            # drop the top-level archive folder
            if len(parts) < 2 or parts[0] not in config.SECTIONS or not name.endswith(".txt"):
                continue
            target = out.joinpath(*parts)
            if not target.resolve().is_relative_to(out.resolve()):
                continue                            # never write outside data/raw
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(name))
    return out


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split a reST-style text file into (heading path, body) pairs.

    Headings are a line followed by an underline of =, -, *, ^ ... The first underline
    character seen is level 1, the next new one level 2, and so on.
    """
    lines = text.splitlines()
    levels: list[str] = []
    path: list[str] = []
    out: list[tuple[str, str]] = []
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            out.append((" > ".join(path), content))
        body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and UNDERLINE.match(nxt) and len(nxt.strip()) >= len(line.strip()) - 1:
            flush()
            ch = nxt.strip()[0]
            if ch not in levels:
                levels.append(ch)
            depth = levels.index(ch)
            del path[depth:]
            path.append(line.strip())
            i += 2
            continue
        if not UNDERLINE.match(line):               # drop overlines above titles
            body.append(line)
        i += 1
    flush()
    return out


def pack(body: str, limit: int) -> list[str]:
    """Pack paragraphs into pieces of at most ~limit characters, never cutting a paragraph
    unless that single paragraph is itself longer than the limit."""
    pieces: list[str] = []
    cur = ""
    for para in re.split(r"\n\s*\n", body):
        para = para.rstrip()
        if not para.strip():
            continue
        while len(para) > limit * 1.5:              # oversized paragraph: cut on a line break
            cut = para.rfind("\n", 0, limit)
            cut = cut if cut > limit // 2 else limit
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(para[:cut])
            para = para[cut:]
        if cur and len(cur) + len(para) + 2 > limit:
            pieces.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        pieces.append(cur)
    return pieces


def build_chunks(raw: Path | None = None, limit: int = config.CHUNK_CHARS) -> list[Chunk]:
    raw = raw or config.RAW
    chunks: list[Chunk] = []
    for path in sorted(raw.rglob("*.txt")):
        doc = path.relative_to(raw).with_suffix("").as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for section, body in split_sections(text):
            for piece in pack(body, limit):
                if len(piece) < 80:                 # stray captions, index stubs
                    continue
                chunks.append(Chunk(len(chunks), doc, section or doc, piece))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path | None = None) -> Path:
    path = path or config.INDEX / "chunks.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return path


def load_chunks(path: Path | None = None) -> list[Chunk]:
    path = path or config.INDEX / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
