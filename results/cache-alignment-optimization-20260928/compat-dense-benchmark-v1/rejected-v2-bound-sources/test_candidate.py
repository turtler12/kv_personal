from __future__ import annotations

from dataclasses import dataclass
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

import candidate
import runner


def _sparse_plan() -> Any:
    research = str(runner.ROOT / "research")
    if research not in sys.path:
        sys.path.insert(0, research)
    from router.research.real_kv_transfer.cross_family_alignment_fast import token_overlap_plan

    return token_overlap_plan(((0, 1), (1, 2)), ((0, 1), (1, 2)), text_length=2)


def test_sparse_dense_candidate_matches_dense_and_preserves_gradient() -> None:
    plan = _sparse_plan()
    features = torch.randn(2, 3, dtype=torch.float32, requires_grad=True)
    recorder = candidate.AlignmentRecorder("sparse", "sparse-to-dense-gemm", "digest")
    actual = candidate.make_sparse_dense_reducer(recorder)(features, plan)
    expected = torch.matmul(plan.to_dense(), features)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    assert features.grad is not None
    recorder.finalize()
    assert recorder.row_metadata(applied=True)["alignment_call_count"] == 1


@dataclass
class AliasedPlan:
    first: torch.Tensor
    second: torch.Tensor
    metadata: tuple[torch.Tensor, ...]


def test_unique_storage_accounting_counts_alias_once_and_metadata_once() -> None:
    base = torch.arange(8, dtype=torch.int64)
    metadata = torch.ones(3, dtype=torch.float32)
    plan = AliasedPlan(base, base[2:], (metadata,))
    evidence = candidate.sparse_plan_storage(plan)
    assert evidence["sparse_plan_bytes"] == (
        base.untyped_storage().nbytes() + metadata.untyped_storage().nbytes()
    )
    assert len(evidence["unique_storages"]) == 2


def test_sparse_candidate_rejects_over_ceiling_before_to_dense() -> None:
    called = {"dense": 0}

    class Oversized:
        target_tokens = candidate.MATRIX_BYTE_LIMIT // 4 + 1
        source_tokens = 1
        weight = torch.ones(1, dtype=torch.float32)

        def to_dense(self) -> torch.Tensor:
            called["dense"] += 1
            return torch.empty(0)

    reducer = candidate.make_sparse_dense_reducer(
        candidate.AlignmentRecorder("sparse", "sparse-to-dense-gemm", "digest")
    )
    with pytest.raises(MemoryError, match="8 MiB"):
        reducer(torch.ones(1, 1), Oversized())
    assert called == {"dense": 0}


class FakePreprocessor:
    def __init__(self, plan: torch.Tensor) -> None:
        self.plan = plan
        self.prefixes: list[str] = []

    def prefill(self, prefix: str, callback: Any, *, overlap: bool) -> tuple[Any, Any]:
        self.prefixes.append(prefix)
        source = SimpleNamespace(ids=(1, 2))
        target = SimpleNamespace(ids=(3, 4))
        output = callback(source.ids)
        return SimpleNamespace(plan=self.plan, source=source, target=target), output


class FakeExperiment:
    def __init__(self) -> None:
        self.args = SimpleNamespace(alignment="overlap", normalize_keys=False)
        self.device = "cpu"
        self.mapper = lambda value: value + 1
        self.target_tokenizer = object()

    def source(self, **_: Any) -> Any:
        return SimpleNamespace(past_key_values="source-cache")

    def ids(self, _: Any, __: str) -> torch.Tensor:
        return torch.tensor([[7, 8]], dtype=torch.long)

    def target(self, **kwargs: Any) -> Any:
        return SimpleNamespace(logits=torch.zeros(1, 2, 3), past_key_values=kwargs["past_key_values"])


class FakeImplementation:
    @staticmethod
    def content_cache(_: Any, __: Any) -> torch.Tensor:
        return torch.arange(6, dtype=torch.float32).reshape(2, 3)

    @staticmethod
    def cache_from_content(content: torch.Tensor, *_: Any) -> torch.Tensor:
        return content


@pytest.mark.parametrize("control", ["mapped", "sourcezero", "targetzero"])
def test_dense_pipeline_proxy_records_real_matmul_and_control_order(
    control: str,
) -> None:
    research = str(runner.ROOT / "research")
    if research not in sys.path:
        sys.path.insert(0, research)
    from router.research.real_kv_transfer import cross_family_fast_pipeline as pipeline

    original_namespace = pipeline.torch
    global_matmul = torch.matmul
    recorder = candidate.AlignmentRecorder("dense", "dense-gemm", "variant")
    preprocessor = FakePreprocessor(torch.eye(2, dtype=torch.float32))
    with runner.alignment_scope(pipeline, runner.ARMS[0], recorder, candidate, torch):
        result = pipeline.mapped_prefill(
            FakeExperiment(), FakeImplementation(), cast(Any, preprocessor), "prefix", "suffix",
            overlap=False, control=control,
        )
    assert pipeline.torch is original_namespace
    assert torch.matmul is global_matmul
    recorder.finalize()
    assert recorder.row_metadata(applied=True)["alignment_call_count"] == 1
    if control == "sourcezero":
        assert torch.count_nonzero(result.aligned_content) == 0
        assert torch.all(result.mapped_content == 1)
    elif control == "targetzero":
        assert torch.count_nonzero(result.aligned_content) > 0
        assert torch.count_nonzero(result.mapped_content) == 0
    else:
        assert torch.count_nonzero(result.aligned_content) > 0


def test_dense_pipeline_proxy_restores_after_exception() -> None:
    module = SimpleNamespace(torch=torch, apply_alignment=lambda *_: None)
    original_torch = module.torch
    original_reducer = module.apply_alignment
    recorder = candidate.AlignmentRecorder("dense", "dense-gemm", "variant")
    with pytest.raises(RuntimeError, match="stop"):
        with runner.alignment_scope(module, runner.ARMS[0], recorder, candidate, torch):
            raise RuntimeError("stop")
    assert module.torch is original_torch
    assert module.apply_alignment is original_reducer


def test_reference_metadata_has_no_alignment_or_memory() -> None:
    assert runner.reference_metadata() == {
        "alignment_applied": False,
        "alignment_constructor": "none",
        "alignment_reducer": "none",
        "alignment_call_count": 0,
        "matrix_metadata": None,
    }


def test_wrongsource_swaps_prefix_and_uses_mapped_pipeline_control() -> None:
    case = {"prefix": "original", "wrong_prefix": "counterfactual"}
    assert runner.mapped_invocation(case, "wrongsource") == ("counterfactual", "mapped")
    assert runner.mapped_invocation(case, "sourcezero") == ("original", "sourcezero")
    assert runner.mapped_invocation(case, "targetzero") == ("original", "targetzero")
    with pytest.raises(ValueError, match="does not use mapped"):
        runner.mapped_invocation(case, "native")


def test_sparse_storage_and_digest_are_deferred_until_finalize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _sparse_plan()
    calls: list[str] = []
    real_storage = candidate.sparse_plan_storage
    real_digest = candidate.plan_digest

    def storage(value: Any) -> dict[str, Any]:
        calls.append("storage")
        return real_storage(value)

    def digest(value: Any) -> str:
        calls.append("digest")
        return real_digest(value)

    monkeypatch.setattr(candidate, "sparse_plan_storage", storage)
    monkeypatch.setattr(candidate, "plan_digest", digest)
    recorder = candidate.AlignmentRecorder("sparse", "sparse-to-dense-gemm", "variant")
    output = candidate.make_sparse_dense_reducer(recorder)(torch.ones(2, 1), plan)
    assert output.shape == (2, 1)
    assert calls == []
    with pytest.raises(RuntimeError, match="must be finalized"):
        recorder.row_metadata(applied=True)
    recorder.finalize()
    assert calls == ["storage", "digest"]
