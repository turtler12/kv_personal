"""vLLM decode of kvt prefixes: a KV connector injecting exported caches (``inject``) through per-architecture cache
plugins (``arch``, ``mla_dsa``, ``gqa``), the shared on-disk layout (``layout``), the server launcher (``serve``), the
old batch driver (``decode``) and GPU gates (``gates/``). Never imports ``kvt``."""

from __future__ import annotations

import hashlib
from pathlib import Path


def code_digest() -> str:
    """sha256 (16 hex) of this package's modules: a running server's connector must be this code."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]
