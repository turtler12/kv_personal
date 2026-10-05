"""kvt — a clean prefill→decode KV-cache transfer toolkit (same-family ridge mapper).

Public API:
    learn(prefill, decode)                     -> cache or fit a ridge mapper
    evaluate_benchmark(benchmarks, A, [B,...]) -> QA accuracy: A-A / A-B / B-B
    evaluate_lm(A, B)                          -> LM metrics: A-B vs B-B
    run_latency(A, B)                          -> CUDA-synced transfer vs baseline-prefill
    load_model(name), REGISTRY, list_benchmarks()
"""

from __future__ import annotations

from .benchmarks import list_benchmarks
from .evaluate_benchmark import evaluate_benchmark
from .evaluate_lm import evaluate_lm
from .learn import LearnedMapper, learn
from .registry import REGISTRY, available, load_model
from .run_latency import run_latency

__all__ = [
    "LearnedMapper",
    "REGISTRY",
    "available",
    "evaluate_benchmark",
    "evaluate_lm",
    "learn",
    "list_benchmarks",
    "load_model",
    "run_latency",
]
