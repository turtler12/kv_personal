from __future__ import annotations

import json
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import evaluate_context_extension_v1 as evaluator


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def prepared_fixture(root: Path) -> dict[str, Any]:
    prepared = root / evaluator.OUTPUT_NAME / "prepare"
    write(prepared / "smoke-cases.json", [])
    write(prepared / "measured-cases.json", [])
    audit = {
        "validation_passed": True,
        "no_outcome_based_retries": True,
        "fresh_generation": True,
        "exclusion_nonoverlap": True,
        "smoke_measurement_disjoint": True,
        "counterfactual_answers_changed": 195,
        "files": {
            "smoke-cases.json": evaluator.sha(prepared / "smoke-cases.json"),
            "measured-cases.json": evaluator.sha(prepared / "measured-cases.json"),
        },
    }
    write(prepared / "generation-audit.json", audit)
    files = {
        name: evaluator.sha(prepared / name)
        for name in ("smoke-cases.json", "measured-cases.json", "generation-audit.json")
    }
    done = {
        "schema_version": "scale72-context-extension-preparation/v1",
        "status": "complete",
        "cpu_only": True,
        "cuda_initialized": False,
        "seed": 202610067,
        "buckets": list(evaluator.LENGTHS),
        "max_new_tokens": 8,
        "smoke_cases": 3,
        "measured_cases": 192,
        "smoke_bases": 1,
        "measured_bases": 64,
        "files": files,
        "smoke_cases_sha256": files["smoke-cases.json"],
        "measured_cases_sha256": files["measured-cases.json"],
        "generation_audit_sha256": files["generation-audit.json"],
        "no_outcome_based_retries": True,
        "fresh_generation": True,
        "exclusion_nonoverlap": True,
        "smoke_measurement_disjoint": True,
        "counterfactual_answers_changed": 195,
        "total_budget_policy": (
            "target_prefix_tokens + suffix_tokens + max_new_tokens <= bucket"
        ),
        "source_manifest_sha256": "s" * 64,
    }
    write(prepared / "DONE.json", done)
    return done


def test_preparation_binds_exact_files_without_compile_time_output_pin(tmp_path: Path) -> None:
    prepared_fixture(tmp_path)
    cases, lineage = evaluator.verify_prepared(tmp_path, "smoke")
    assert cases == []
    assert lineage["prepare_done_sha256"] == evaluator.sha(
        tmp_path / evaluator.OUTPUT_NAME / "prepare/DONE.json")

    write(tmp_path / evaluator.OUTPUT_NAME / "prepare/smoke-cases.json", [{"private": True}])
    with pytest.raises(RuntimeError, match="preparation contract differs"):
        evaluator.verify_prepared(tmp_path, "smoke")


class Tokenizer:
    def __init__(self, source: bool = False) -> None:
        self.source = source

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text == "Q":
            return [2] * 4
        prefix = text.removesuffix("Q")
        if prefix.startswith(("P", "W")):
            target = int(prefix[1:])
            count = 100 if self.source else target
            return [1] * count + ([2] * 4 if text.endswith("Q") else [])
        return [3]


def case(base: str, bucket: int) -> dict[str, Any]:
    prefix = bucket - evaluator.MAX_NEW_TOKENS - 4
    question_index = int(base.rsplit("-", 1)[-1]) % 8 if base.startswith("base-") else 0
    return {
        "id": f"{base}-{bucket}",
        "base_id": base,
        "bucket": bucket,
        "prefix": f"P{prefix}",
        "wrong_prefix": f"W{prefix}",
        "empty": "E",
        "suffix": "Q",
        "answer": "A",
        "wrong_answer": "B",
        "target_prefix_tokens": prefix,
        "source_tokens": 100,
        "suffix_tokens": 4,
        "max_new_tokens": 8,
        "total_token_budget": bucket,
        "unused_budget_tokens": 0,
        "next_padding_unit_tokens": 7,
        "question_index": question_index,
    }


def runtime() -> Any:
    return SimpleNamespace(source_tokenizer=Tokenizer(source=True), target_tokenizer=Tokenizer())


def test_case_geometry_enforces_shared_bases_and_total_budget() -> None:
    smoke = [case("smoke", length) for length in evaluator.LENGTHS]
    proof = evaluator.validate_cases(smoke, runtime(), measured=False)
    assert proof["length_counts"] == {str(length): 1 for length in evaluator.LENGTHS}
    assert proof["unused_total_budget_tokens"]["32768"] == {"min": 0, "max": 0}

    measured = [case(f"base-{index:02d}", length)
                for index in range(64) for length in evaluator.LENGTHS]
    assert evaluator.validate_cases(measured, runtime(), measured=True)["unique_bases"] == 64
    measured[-1]["target_prefix_tokens"] += 1
    with pytest.raises(RuntimeError, match="token geometry differs"):
        evaluator.validate_cases(measured, runtime(), measured=True)


def test_context_and_optimized_runtime_policies_are_exact() -> None:
    context = SimpleNamespace(
        source=SimpleNamespace(config=SimpleNamespace(
            max_position_embeddings=131072, _attn_implementation="sdpa")),
        target=SimpleNamespace(config=SimpleNamespace(
            max_position_embeddings=32768, rope_scaling=None,
            _attn_implementation="sdpa")),
    )
    assert evaluator.verify_context_runtime(context)["target_max_position_embeddings"] == 32768
    dense = SimpleNamespace(config=SimpleNamespace(
        precision="bf16_folded", cache_builder="batched", layer_chunk_size=8,
        alignment_mode="dense"))
    sparse = SimpleNamespace(config=SimpleNamespace(
        precision="bf16_folded", cache_builder="batched", layer_chunk_size=8,
        alignment_mode="sparse"))
    assert evaluator.verify_optimized_pair(dense, sparse)["dense"]["layer_chunk_size"] == 8
    context.target.config.rope_scaling = {"type": "dynamic"}
    with pytest.raises(RuntimeError, match="context runtime differs"):
        evaluator.verify_context_runtime(context)


class Scalar:
    def __init__(self, value: int) -> None:
        self.value = value

    def item(self) -> int:
        return self.value


class Logits:
    def __init__(self, value: int, finished: dict[str, bool] | None = None) -> None:
        self.value = value
        self.finished = finished

    def __getitem__(self, _key: Any) -> Logits:
        return self

    def detach(self) -> Logits:
        return self

    def argmax(self, _dimension: int) -> Scalar:
        if self.finished is not None:
            assert self.finished["value"] is True
        return Scalar(self.value)


def _eos_ids(_target: Any) -> set[int]:
    return {9}


def test_terminal_capture_records_exact_eos_after_timed_evaluator_returns() -> None:
    finished = {"value": False}

    class Target:
        hook: Any = None

        def register_forward_hook(self, hook: Any) -> Any:
            self.hook = hook
            return SimpleNamespace(remove=lambda: None)

    target = Target()

    def original(runtime: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        target.hook(target, (), SimpleNamespace(logits=Logits(4, finished)))
        target.hook(target, (), SimpleNamespace(logits=Logits(9, finished)))
        finished["value"] = True
        return {
            "arm": "native", "target_prefix_tokens": 100,
            "target_forward_lengths": [104, 1],
            "generated_ids": [4], "terminated": True,
        }

    original.__globals__["_eos_ids"] = _eos_ids
    module = SimpleNamespace(evaluate_one=original)
    with evaluator.capture_terminal_tokens(module):
        row = module.evaluate_one(SimpleNamespace(target=target))
    assert row["terminal_token_id"] == 9
    assert row["generated_ids_with_terminal"] == [4, 9]
    assert row["terminal_token_hook_bookkeeping_included_in_timing"] is True
    assert row["terminal_token_argmax_outside_timing"] is True


def test_terminal_capture_finds_helper_through_actual_torch_no_grad_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_root = Path(__file__).resolve().parents[2] / "research/router/research"
    monkeypatch.syspath_prepend(str(package_root))
    production = importlib.import_module(
        "router.research.real_kv_transfer.cross_family_scale_eval")
    assert production.evaluate_one.__globals__.get("_eos_ids") is None
    holder = SimpleNamespace(evaluate_one=production.evaluate_one)
    with evaluator.capture_terminal_tokens(holder):
        assert holder.evaluate_one is not production.evaluate_one
    assert holder.evaluate_one is production.evaluate_one


@pytest.mark.parametrize(
    ("row", "logit_ids", "terminal"),
    [
        ({"arm": "native", "target_prefix_tokens": 100,
          "target_forward_lengths": [104], "generated_ids": [], "terminated": True},
         [9], 9),
        ({"arm": "split_native", "target_prefix_tokens": 100,
          "target_forward_lengths": [100, 4, 1], "generated_ids": [4],
          "terminated": True}, [77, 4, 9], 9),
        ({"arm": "mapped", "target_prefix_tokens": 100,
          "target_forward_lengths": [4, 1, 1, 1, 1, 1, 1, 1],
          "generated_ids": list(range(8)), "terminated": False}, list(range(8)), None),
    ],
)
def test_terminal_trace_handles_immediate_eos_split_prefix_and_eight_tokens(
    row: dict[str, Any], logit_ids: list[int], terminal: int | None
) -> None:
    result = evaluator.annotate_terminal_trace(
        row, [Logits(value) for value in logit_ids], {9})
    assert result["terminal_token_id"] == terminal


def test_protocol_gates_are_independent_of_recall_quality() -> None:
    common = {
        "case": "case", "finite_logits": True, "correct": False,
        "generated_ids": [4], "terminated": True, "terminal_token_id": 9,
        "eos_token_ids": [9], "target_prefix_tokens": 100, "suffix_tokens": 4,
    }
    rows = [
        {**common, "repeat": repeat, "arm": arm}
        for repeat in range(3) for arm in ("native", "dense", "sparse")
    ] + [
        {**common, "repeat": 0, "arm": arm}
        for arm in ("split_native", "wrong_source", "wrong_native", "source_zero",
                    "target_zero", "no_context")
    ]
    gates = evaluator.protocol_gates({"gates": {
        "dense_sparse_generated_token_eos_exact": True,
        "all_timing_logits_finite": True,
    }}, rows)
    assert all(gates.values())
    gates["dense_sparse_generated_token_eos_exact"] = False
    gates["native_split_native_output_exact"] = False
    assert all(evaluator.required_protocol_gates("measured", gates).values())
    assert not all(evaluator.required_protocol_gates("smoke", gates).values())

    rows[2]["terminal_token_id"] = 8
    failed = evaluator.protocol_gates({"gates": {
        "dense_sparse_generated_token_eos_exact": True,
        "all_timing_logits_finite": True,
    }}, rows)
    assert failed["dense_sparse_generated_token_eos_exact"] is False
    rows[2]["terminal_token_id"] = 9
    rows[9]["generated_ids"] = [5]
    failed = evaluator.protocol_gates({"gates": {
        "dense_sparse_generated_token_eos_exact": True,
        "all_timing_logits_finite": True,
    }}, rows)
    assert failed["native_split_native_output_exact"] is False


def test_measured_stage_requires_protocol_smoke_but_not_quality(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / evaluator.OUTPUT_NAME
    write(output / "smoke/DONE.json", {
        "status": "complete",
        "stage": "context_extension_smoke",
        "protocol_passed": True,
        "quality_passed": False,
    })

    def reached(_root: Path) -> int:
        raise LookupError("reached-lock-admission")

    monkeypatch.setattr(evaluator, "inherited_lock_fd", reached)
    with pytest.raises(LookupError, match="reached-lock-admission"):
        evaluator.run(tmp_path, output, "measured")

    write(output / "smoke/DONE.json", {
        "status": "complete", "stage": "context_extension_smoke",
        "protocol_passed": False,
    })
    with pytest.raises(RuntimeError, match="successful smoke protocol"):
        evaluator.run(tmp_path, output, "measured")
