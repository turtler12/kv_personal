"""Deterministic CPU tests for native-only calibration evidence."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("native_eval", HERE / "native_eval.py")
assert SPEC is not None and SPEC.loader is not None
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)


class Cache:
    def __init__(self, length: int, step: int) -> None:
        self.length = length
        self.step = step

    def get_seq_length(self) -> int:
        return self.length


class FakeCampaign:
    @staticmethod
    def digest(value: Any) -> str:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def exact_answer_ids(_runtime: Any, _rendered: Any, answer: str) -> list[int]:
        assert answer in {"amber", "peach"}
        return [7, 8, 9]


class FakeModel:
    training = False

    def __init__(self, runtime: "FakeRuntime") -> None:
        self.runtime = runtime
        self.nonfinite = False
        self.wrong_teacher = False
        self.bad_teacher_trace = False
        self.raise_teacher = False
        self.trainable = False

    def parameters(self) -> Any:
        return iter((SimpleNamespace(requires_grad=self.trainable),))

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        use_cache: bool,
        logits_to_keep: int,
        past_key_values: Cache | None = None,
    ) -> Any:
        if not use_cache and self.raise_teacher:
            raise RuntimeError("teacher failure")
        cache_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        values = input_ids.detach().cpu().tolist()
        row = {
            "model_id": "phi3", "process_id": 1,
            "model_artifacts_sha256": "a" * 64,
            "input_tokens": int(input_ids.shape[-1]),
            "input_ids_sha256": FakeCampaign.digest(values),
            "cache_present": past_key_values is not None,
            "cache_seq_length": cache_length,
            "prefix_tokens_forwarded": self.runtime._native_prefix_length,
            "used_native_prefix": bool(self.runtime._native_prefix_length),
            "generated_native_prefix": bool(self.runtime._native_prefix_length),
            "purpose": self.runtime._forward_purpose,
        }
        if not use_cache and self.bad_teacher_trace:
            row["cache_present"] = True
        self.runtime.trace.append(row)
        logits = torch.full((1, logits_to_keep, 16), -4.0)
        if not use_cache:
            targets = [6, 8, 9] if self.wrong_teacher else [7, 8, 9]
            for index, token in enumerate(targets):
                logits[0, index, token] = 4.0
        else:
            step = 0 if past_key_values is None else past_key_values.step
            target = (7, 8, 9)[step]
            logits[0, -1, target] = 4.0
        if self.nonfinite:
            logits[0, 0, 0] = float("nan")
        step = 1 if past_key_values is None else past_key_values.step + 1
        return SimpleNamespace(
            logits=logits,
            past_key_values=Cache(cache_length + int(input_ids.shape[-1]), step),
        )


class FakeTokenizer:
    @staticmethod
    def decode(tokens: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return "amber" if tokens == [7, 8] else "wrong"


class FakeRuntime:
    """Minimal runtime preserving the bound ModelRuntime.answer semantics."""

    def __init__(self) -> None:
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None
        self.eos_ids = {9}
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel(self)
        self.trace_mutation: str | None = None

    @staticmethod
    def ids(values: list[int]) -> torch.Tensor:
        return torch.tensor([values], dtype=torch.long)

    @staticmethod
    def render(_case: dict[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        return {
            "prefix_ids": [3, 5] if counterfactual else [2, 4],
            "suffix_ids": [6],
        }

    def answer(
        self,
        rendered: dict[str, Any],
        *,
        mode: str = "native",
        max_new_tokens: int = 32,
    ) -> dict[str, Any]:
        assert mode == "native"
        self.trace.clear()
        self._native_prefix_length = len(rendered["prefix_ids"])
        try:
            output = self.model(
                input_ids=self.ids(rendered["prefix_ids"] + rendered["suffix_ids"]),
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            self._native_prefix_length = 0
        first_logits = output.logits[:, -1:].detach().float().cpu()
        tokens: list[int] = []
        terminated = False
        for index in range(max_new_tokens):
            token = output.logits[:, -1].argmax(-1)
            value = int(token.item())
            if value in self.eos_ids:
                terminated = True
                break
            tokens.append(value)
            if index + 1 == max_new_tokens:
                break
            output = self.model(
                input_ids=token[:, None],
                past_key_values=output.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
        forward_trace = self.trace.copy()
        if self.trace_mutation == "missing":
            forward_trace.pop()
        elif self.trace_mutation == "extra":
            forward_trace.append(dict(forward_trace[-1]))
        return {
            "response": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "tokens": tokens,
            "terminated": terminated,
            "forward_trace": forward_trace,
            "first_logits": first_logits,
        }


CASE = {
    "answer": "amber",
    "counterfactual_answer": "peach",
    "document": "fresh",
    "counterfactual_document": "fresh changed",
    "question": "Which color?",
}


def _evaluate(runtime: FakeRuntime | None = None, *, counterfactual: bool = False) -> dict[str, Any]:
    return E.evaluate_direction(
        torch,
        runtime or FakeRuntime(),
        FakeCampaign,
        CASE,
        counterfactual=counterfactual,
        execution_id="layout-a:pair-001:original",
    )


def test_exact_native_direction_records_teacher_and_bound_answer_semantics() -> None:
    result = _evaluate()
    assert result["schema"] == "native-comparison-calibration-direction/v1"
    assert result["gold_ids"] == [7, 8, 9]
    assert result["teacher_argmax_ids"] == [7, 8, 9]
    assert result["teacher_per_token_match"] == [True, True, True]
    assert result["generated_tokens"] == [7, 8]
    assert result["terminated"] is True
    assert result["teacher_exact_eos"] is True
    assert result["greedy_exact_answer"] is True
    assert result["exact_eos"] is True
    assert result["forward_count"] == 4
    assert result["teacher_forward_trace"][0]["purpose"] == "native-calibration:teacher"
    assert all(row["purpose"] == "native-calibration:greedy" for row in result["generation_forward_trace"])
    assert result["adapter_used"] is False
    assert result["source_capture_used"] is False
    assert result["training_performed"] is False
    assert result["quality_certified"] is False
    assert "omits" in result["stop_token_limitation"]
    json.dumps(result, allow_nan=False)


def test_counterfactual_uses_counterfactual_answer_and_rendering() -> None:
    result = _evaluate(counterfactual=True)
    assert result["variant"] == "counterfactual"
    assert result["render_geometry"]["prefix_ids_sha256"] == FakeCampaign.digest([3, 5])


def test_teacher_mismatch_is_measured_without_becoming_exact() -> None:
    runtime = FakeRuntime()
    runtime.model.wrong_teacher = True
    result = _evaluate(runtime)
    assert result["teacher_per_token_match"] == [False, True, True]
    assert result["teacher_exact_eos"] is False
    assert result["greedy_exact_answer"] is True
    assert result["exact_eos"] is False
    assert result["teacher_nll"] > 0


def test_trace_and_nonfinite_evidence_fail_closed() -> None:
    runtime = FakeRuntime()
    runtime.model.bad_teacher_trace = True
    with pytest.raises(E.NativeEvaluationError, match="teacher native-prefix trace"):
        _evaluate(runtime)

    runtime = FakeRuntime()
    runtime.model.nonfinite = True
    with pytest.raises(E.NativeEvaluationError, match="nonfinite"):
        _evaluate(runtime)


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_greedy_trace_must_account_for_every_generated_token_and_stop(
    mutation: str,
) -> None:
    runtime = FakeRuntime()
    runtime.trace_mutation = mutation
    with pytest.raises(E.NativeEvaluationError, match="greedy forward inventory"):
        _evaluate(runtime)


def test_runtime_state_resets_after_teacher_failure() -> None:
    runtime = FakeRuntime()
    runtime.model.raise_teacher = True
    with pytest.raises(RuntimeError, match="teacher failure"):
        _evaluate(runtime)
    assert runtime._native_prefix_length == 0
    assert runtime._forward_purpose is None


def test_requires_preexisting_frozen_eval_runtime() -> None:
    runtime = FakeRuntime()
    runtime.model.training = True
    with pytest.raises(E.NativeEvaluationError, match="frozen in eval"):
        _evaluate(runtime)

    runtime = FakeRuntime()
    runtime.model.trainable = True
    with pytest.raises(E.NativeEvaluationError, match="parameters"):
        _evaluate(runtime)


def test_fake_tracks_bound_modelruntime_answer_and_exact_id_semantics() -> None:
    campaign_path = (
        HERE.parent / "mps-qwen-phi-multiquery-memory4-probe-v1"
        / "execution-mesh_campaign.py"
    )
    source = campaign_path.read_text()
    tree = ast.parse(source)
    runtime_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ModelRuntime"
    )
    answer = next(
        node for node in runtime_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "answer"
    )
    exact_ids = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "exact_answer_ids"
    )
    answer_source = ast.get_source_segment(source, answer)
    exact_source = ast.get_source_segment(source, exact_ids)
    assert answer_source is not None and exact_source is not None
    assert '"tokens": tokens' in answer_source
    assert '"terminated": terminated' in answer_source
    assert '"forward_trace": self.trace.copy()' in answer_source
    assert '"first_logits": first_logits' in answer_source
    assert "if value in self.eos_ids" in answer_source
    assert "tokens.append(value)" in answer_source
    assert "[runtime.primary_eos_id]" in exact_source
