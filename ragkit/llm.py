"""Minimal Ollama chat client (plain HTTP, no SDK)."""
from __future__ import annotations

import json
from typing import Iterator

import httpx

from . import config


def _payload(messages: list[dict], schema: dict | None, stream: bool, temperature: float) -> dict:
    body = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "stream": stream,
        # num_ctx is always set: Ollama's default can ask for more memory than the machine has.
        "options": {"num_ctx": config.NUM_CTX, "temperature": temperature},
    }
    if schema:
        body["format"] = schema
    return body


def chat(messages: list[dict], schema: dict | None = None, temperature: float = 0.0) -> str:
    r = httpx.post(f"{config.OLLAMA_URL}/api/chat",
                   json=_payload(messages, schema, False, temperature), timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"]


def chat_json(messages: list[dict], schema: dict, temperature: float = 0.0) -> dict:
    return json.loads(chat(messages, schema, temperature))


def stream(messages: list[dict], temperature: float = 0.0) -> Iterator[str]:
    with httpx.stream("POST", f"{config.OLLAMA_URL}/api/chat",
                      json=_payload(messages, None, True, temperature), timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                piece = json.loads(line).get("message", {}).get("content", "")
                if piece:
                    yield piece
