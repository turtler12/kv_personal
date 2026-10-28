"""vLLM decode of kvt prefixes: a KV connector injecting exported caches (``inject``) through per-architecture cache
plugins (``arch``, ``mla_dsa``, ``gqa``, ``gemma4``, ``dsv4``), the shared on-disk layout (``layout``), the server
launcher (``serve``), the old batch driver (``decode``) and GPU gates (``gates/``). Never imports ``kvt``."""

from __future__ import annotations

import hashlib
from pathlib import Path


def code_digest() -> str:
    """sha256 (16 hex) of this package's modules: a running server's connector must be this code."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def revision_of(model: str | Path) -> str:
    """The pinned revision of a local HF snapshot directory (``.../snapshots/<commit>``); "" otherwise."""
    p = Path(model)
    return p.name if p.parent.name == "snapshots" else ""


def tokenizer_sha(model: str | Path) -> str:
    """sha256 (16 hex) of a checkpoint directory's ``tokenizer.json`` ("" without one)."""
    f = Path(model) / "tokenizer.json"
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.is_file() else ""
