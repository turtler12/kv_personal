"""Tiny query-aware DeltaNet chunk selector for cold-prefill experiments.

This module intentionally depends only on PyTorch and the Python standard library.
The recurrent memory uses the delta rule

    S_t = S_(t-1) + beta_t (v_t - S_(t-1) k_t) k_t^T

rather than an additive update merely carrying the DeltaNet name.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

TokenInput = Union[str, Sequence[int], Tensor]


@dataclass(frozen=True)
class SelectorConfig:
    vocab_size: int = 4096
    model_dim: int = 32
    chunk_size: int = 16
    top_k: int = 2
    head_chunks: int = 1
    tail_chunks: int = 1


@dataclass
class SelectionTelemetry:
    original_token_count: int
    retained_token_count: int
    original_chunk_count: int
    retained_chunk_count: int
    selector_latency_ms: float


@dataclass
class SelectionResult:
    token_ids: List[int]
    retained_chunk_indices: List[int]
    chunk_scores: List[float]
    telemetry: SelectionTelemetry


class HashTokenizer:
    """Deterministic, dependency-free whitespace tokenizer for demonstrations."""

    def __init__(self, vocab_size: int):
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        self.vocab_size = vocab_size

    def encode(self, text: str) -> List[int]:
        ids = []
        for token in text.split():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            ids.append(1 + int.from_bytes(digest, "little") % (self.vocab_size - 1))
        return ids


class QueryAwareDeltaNetSelector(nn.Module):
    def __init__(self, config: SelectorConfig = SelectorConfig(), tokenizer=None):
        super().__init__()
        if config.model_dim < 1 or config.chunk_size < 1:
            raise ValueError("model_dim and chunk_size must be positive")
        self.config = config
        self.tokenizer = tokenizer or HashTokenizer(config.vocab_size)
        d = config.model_dim
        self.embedding = nn.Embedding(config.vocab_size, d)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.query = nn.Linear(d, d, bias=False)
        self.write_gate = nn.Linear(d, 1)
        self.score_bias = nn.Linear(d, 1)

    def _ids(self, value: TokenInput) -> List[int]:
        if isinstance(value, str):
            ids = self.tokenizer.encode(value)
        elif isinstance(value, Tensor):
            ids = value.detach().cpu().flatten().tolist()
        else:
            ids = list(value)
        ids = [int(x) for x in ids]
        if any(x < 0 or x >= self.config.vocab_size for x in ids):
            raise ValueError("token ID outside configured vocabulary")
        return ids

    def _chunk_tensor(self, ids: Sequence[int]) -> Tuple[Tensor, List[List[int]]]:
        chunks = [list(ids[i : i + self.config.chunk_size]) for i in range(0, len(ids), self.config.chunk_size)]
        if not chunks:
            return self.embedding.weight.new_empty((0, self.config.model_dim)), []
        summaries = [self.embedding(torch.tensor(c, device=self.embedding.weight.device)).mean(0) for c in chunks]
        return torch.stack(summaries), chunks

    def delta_recurrence(self, summaries: Tensor) -> Tuple[Tensor, Tensor]:
        """Return per-chunk recurrent reads and final fast-weight matrix."""
        d = self.config.model_dim
        state = summaries.new_zeros((d, d))
        reads = []
        for summary in summaries:
            key = torch.nn.functional.normalize(self.key(summary), dim=0)
            value = self.value(summary)
            beta = torch.sigmoid(self.write_gate(summary)).squeeze()
            prediction = state @ key
            state = state + beta * torch.outer(value - prediction, key)
            reads.append(state @ key)
        empty = summaries.new_empty((0, d))
        return (torch.stack(reads) if reads else empty), state

    def score(self, document: TokenInput, query: TokenInput) -> Tuple[Tensor, List[List[int]]]:
        ids, query_ids = self._ids(document), self._ids(query)
        summaries, chunks = self._chunk_tensor(ids)
        if not chunks:
            return summaries.new_empty(0), chunks
        if not query_ids:
            raise ValueError("query must contain at least one token")
        query_emb = self.embedding(torch.tensor(query_ids, device=self.embedding.weight.device)).mean(0)
        query_vec = torch.nn.functional.normalize(self.query(query_emb), dim=0)
        reads, _ = self.delta_recurrence(summaries)
        scores = (reads * query_vec).sum(-1) / math.sqrt(self.config.model_dim)
        scores = scores + self.score_bias(summaries).squeeze(-1)
        return scores, chunks

    @torch.no_grad()
    def select(self, document: TokenInput, query: TokenInput, *, top_k: int | None = None,
               head_chunks: int | None = None, tail_chunks: int | None = None) -> SelectionResult:
        started = time.perf_counter()
        ids = self._ids(document)
        scores, chunks = self.score(ids, query)
        n = len(chunks)
        head = max(0, self.config.head_chunks if head_chunks is None else head_chunks)
        tail = max(0, self.config.tail_chunks if tail_chunks is None else tail_chunks)
        k = max(0, self.config.top_k if top_k is None else top_k)
        forced = set(range(min(head, n))) | set(range(max(0, n - tail), n))
        candidates = [i for i in range(n) if i not in forced]
        ranked = sorted(candidates, key=lambda i: (-float(scores[i]), i))[:k]
        retained = sorted(forced | set(ranked))
        selected_ids = [token for i in retained for token in chunks[i]]
        elapsed = (time.perf_counter() - started) * 1000.0
        telemetry = SelectionTelemetry(len(ids), len(selected_ids), n, len(retained), elapsed)
        return SelectionResult(selected_ids, retained, scores.detach().cpu().tolist(), telemetry)

    def fit_synthetic(self, *, steps: int = 100, batch_size: int = 8, chunks: int = 6,
                      learning_rate: float = 3e-3, seed: int = 0) -> List[float]:
        """Train on examples whose query marker appears in one target chunk."""
        if steps < 0 or batch_size < 1 or chunks < 1:
            raise ValueError("invalid training dimensions")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        losses: List[float] = []
        self.train()
        for _ in range(steps):
            optimizer.zero_grad()
            batch_losses = []
            for _ in range(batch_size):
                target = int(torch.randint(chunks, (1,), generator=generator))
                marker = int(torch.randint(1, self.config.vocab_size, (1,), generator=generator))
                doc = torch.randint(1, self.config.vocab_size, (chunks * self.config.chunk_size,), generator=generator)
                doc[target * self.config.chunk_size] = marker
                scores, _ = self.score(doc, [marker])
                batch_losses.append(torch.nn.functional.cross_entropy(scores.unsqueeze(0), torch.tensor([target], device=scores.device)))
            loss = torch.stack(batch_losses).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        return losses

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        torch.save({"config": asdict(self.config), "state_dict": self.state_dict()}, path)

    @classmethod
    def load_checkpoint(cls, path: Union[str, Path], *, map_location: str = "cpu", tokenizer=None):
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:  # PyTorch before weights_only was introduced
            payload = torch.load(path, map_location=map_location)
        model = cls(SelectorConfig(**payload["config"]), tokenizer=tokenizer)
        model.load_state_dict(payload["state_dict"])
        return model


__all__ = ["HashTokenizer", "QueryAwareDeltaNetSelector", "SelectionResult", "SelectionTelemetry", "SelectorConfig"]
