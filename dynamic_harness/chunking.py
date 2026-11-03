"""Structure-aware chunking for very large contexts.

Chunks respect paragraph boundaries where possible and carry provenance
(character offsets, estimated tokens) so selection decisions can be audited and
chunks can be reassembled in original order (order-preserving selection).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int  # character offset in the original context
    end: int
    text: str
    est_tokens: int
    doc_id: str | None = None  # provenance when the context is a known concatenation


_PARA_RE = re.compile(r"\n\s*\n")


def est_tokens(text: str) -> int:
    """Dependency-free token estimate: ceil(utf-8 bytes / 4), conservative."""
    return math.ceil(len(text.encode("utf-8")) / 4)


def chunk_text(context: str, target_tokens: int = 400, doc_id: str | None = None,
               base_offset: int = 0, start_index: int = 0) -> list[Chunk]:
    """Split into ~target_tokens chunks on paragraph boundaries (hard-split long paragraphs)."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    target_chars = target_tokens * 4  # inverse of the estimate above

    chunks: list[Chunk] = []
    cur_start: int | None = None
    cur_end = 0
    pos = 0

    def flush(end: int) -> None:
        nonlocal cur_start
        if cur_start is None or end <= cur_start:
            return
        text = context[cur_start:end]
        if text.strip():
            chunks.append(Chunk(index=start_index + len(chunks),
                                start=base_offset + cur_start, end=base_offset + end,
                                text=text, est_tokens=est_tokens(text), doc_id=doc_id))
        cur_start = None

    boundaries = [m.start() for m in _PARA_RE.finditer(context)] + [len(context)]
    for b in boundaries:
        para_start, para_end = pos, b
        pos = b
        # advance past the separator for the next paragraph start
        m = _PARA_RE.match(context, b)
        if m:
            pos = m.end()
        if para_end <= para_start:
            continue
        # hard-split oversized paragraphs
        seg = para_start
        while seg < para_end:
            seg_end = min(seg + target_chars, para_end)
            if cur_start is None:
                cur_start = seg
            cur_end = seg_end
            if cur_end - cur_start >= target_chars:
                flush(cur_end)
            seg = seg_end
    flush(cur_end if cur_start is not None else 0)
    return chunks


def chunk_documents(docs: list[tuple[str, str]], target_tokens: int = 400) -> list[Chunk]:
    """Chunk a list of (doc_id, text) as one concatenated context with provenance."""
    chunks: list[Chunk] = []
    offset = 0
    for doc_id, text in docs:
        chunks.extend(chunk_text(text, target_tokens=target_tokens, doc_id=doc_id,
                                 base_offset=offset, start_index=len(chunks)))
        offset += len(text) + 2  # account for the "\n\n" joiner
    return chunks
