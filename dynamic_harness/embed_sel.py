"""Dense embedding selector + reciprocal-rank fusion with BM25.

The lexical failure mode (ContractNLI: recall .00 - hundreds of near-identical
NDAs, the question names no document) needs a semantic signal. This adds a
small embedding model (default BAAI/bge-small-en-v1.5, 384-d) scoring chunks by
cosine, and registers two new SELECTORS entries:

  embed        dense cosine scores alone
  bm25+embed   reciprocal-rank fusion (k=60) of bm25 and dense ranks - the
               robust default fusion in the retrieval literature

Chunk embeddings are computed once per haystack (memoized by chunk-list id,
like selectors.ChunkIndex) - ~1-2s for 13k chunks on one H100 - so per-query
cost stays a single query embedding + one matmul.
"""

from __future__ import annotations

import torch

from .chunking import Chunk
from .selectors import SELECTORS, bm25_scores

EMB: dict = {"tok": None, "model": None, "device": "cuda:0", "cache_key": None, "cache_emb": None}

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load(model_name: str = "BAAI/bge-small-en-v1.5", device: str = "cuda:0") -> None:
    from transformers import AutoModel, AutoTokenizer

    dtype = torch.float16 if device.startswith(("cuda", "mps")) else torch.float32
    EMB["tok"] = AutoTokenizer.from_pretrained(model_name)
    EMB["model"] = AutoModel.from_pretrained(model_name, dtype=dtype).to(device).eval()
    EMB["device"] = device
    register()
    print(f"embed_sel: {model_name} on {device}")


@torch.no_grad()
def _embed(texts: list[str], batch: int = 256) -> torch.Tensor:
    tok, model, dev = EMB["tok"], EMB["model"], EMB["device"]
    outs = []
    for i in range(0, len(texts), batch):
        b = tok(texts[i : i + batch], padding=True, truncation=True, max_length=512,
                return_tensors="pt").to(dev)
        h = model(**b).last_hidden_state[:, 0]  # bge: CLS pooling
        outs.append(torch.nn.functional.normalize(h, dim=-1))
    return torch.cat(outs)


def embed_scores(chunks: list[Chunk], query: str) -> list[float]:
    if EMB["model"] is None:
        raise RuntimeError("embed_sel.load() first")
    key = (id(chunks), len(chunks))
    if EMB["cache_key"] != key:
        EMB["cache_emb"] = _embed([c.text for c in chunks])
        EMB["cache_key"] = key
    q = _embed([_BGE_QUERY_PREFIX + query])
    return (EMB["cache_emb"] @ q.T).squeeze(-1).float().tolist()


def rrf(*score_lists: list[float], k: int = 60) -> list[float]:
    """Reciprocal-rank fusion: robust to incomparable score scales."""
    n = len(score_lists[0])
    fused = [0.0] * n
    for scores in score_lists:
        order = sorted(range(n), key=lambda i: -scores[i])
        for rank, i in enumerate(order):
            fused[i] += 1.0 / (k + rank + 1)
    return fused


def register() -> None:
    SELECTORS["embed"] = embed_scores
    SELECTORS["bm25+embed"] = lambda chunks, query: rrf(
        bm25_scores(chunks, query), embed_scores(chunks, query))
