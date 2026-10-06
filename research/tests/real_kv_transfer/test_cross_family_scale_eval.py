"""CPU tests for the bounded scaled cross-family evaluator."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from router.research.real_kv_transfer.cross_family_scale_eval import (
    ARMS,
    benchmark_native_mapped,
    evaluate,
    evaluate_one,
    summarize_rows,
)


class TinyTokenizer:
    """Deterministic tokenizer stub with stable prefix/suffix boundaries."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in {"red", "blue"}:
            return [1 if text == "red" else 7]
        if text == " suffix":
            return [4, 5]
        if text == "empty":
            return [6]
        if text in {"prefix", "counter"}:
            return [8, 9, 10]
        if text in {"prefix suffix", "counter suffix"}:
            return [8, 9, 10, 4, 5]
        return [20 + index for index, _ in enumerate(text.split())]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join({1: "red", 7: "blue"}.get(token, "") for token in ids)


class TinyCache:
    def __init__(self, length: int):
        self.length = length

    def get_seq_length(self) -> int:
        return self.length


class TinyCausalLM(nn.Module):
    """Small random real torch module exposing the HF causal-LM call contract."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(4)
        self.projection = nn.Linear(4, 8, bias=False)
        self.generation_config = SimpleNamespace(eos_token_id=2)
        self.config = SimpleNamespace(_name_or_path="tiny-random-target")

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: TinyCache | None = None,
        use_cache: bool = True,
        logits_to_keep: int = 1,
    ) -> Any:
        del use_cache, logits_to_keep
        batch, length = input_ids.shape
        logits = self.projection(torch.ones(batch, length, 4))
        # Multi-token calls answer red; one-token decode calls terminate with EOS.
        next_token = 1 if length > 1 else 2
        logits[:, -1].fill_(-20.0)
        logits[:, -1, next_token] = 20.0
        previous = 0 if past_key_values is None else past_key_values.length
        return SimpleNamespace(
            logits=logits, past_key_values=TinyCache(previous + length)
        )


class TinyMapper(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + 3.0


class TinyRuntime:
    def __init__(self) -> None:
        self.source: Any = nn.Identity()
        self.source.config = SimpleNamespace(_name_or_path="tiny-random-source")
        self.target = TinyCausalLM()
        self.mapper = TinyMapper()
        self.source_tokenizer = TinyTokenizer()
        self.target_tokenizer = TinyTokenizer()
        self.target_input_device = torch.device("cpu")
        self.mapper_device = torch.device("cpu")
        self.normalize_target_keys = False
        self.gpu_other_job_utilization = "cpu-test"
        self.source_zero_flags: list[bool] = []
        self.built_content: list[torch.Tensor] = []

    def sync(self) -> None:
        return None

    def target_ids(self, text: str) -> torch.Tensor:
        return torch.tensor([self.target_tokenizer.encode(text)], dtype=torch.long)

    def capture_source(self, prefix: str, instrument: bool = False) -> Any:
        count = len(self.source_tokenizer.encode(prefix))
        target_count = len(self.target_tokenizer.encode(prefix))
        stages = None
        if instrument:
            stages = {
                "tokenize_alignment": 0.1,
                "source_prefill": 0.2,
                "inverse_rope_pool": 0.3,
                "source_to_mapper": 0.4,
            }
        return SimpleNamespace(
            features=torch.ones(1, target_count, 2),
            source_tokens=count,
            target_tokens=target_count,
            stage_ms=stages,
        )

    def predict_content(
        self, features: torch.Tensor, source_zero: bool = False
    ) -> torch.Tensor:
        self.source_zero_flags.append(source_zero)
        if source_zero:
            features = torch.zeros_like(features)
        return self.mapper(features)

    def build_cache_from_content(
        self, content: torch.Tensor, batch_size: int = 1
    ) -> TinyCache:
        assert batch_size == 1
        self.built_content.append(content.detach().clone())
        return TinyCache(int(content.shape[1]))


def _case(index: int = 0, bucket: int = 90) -> dict[str, Any]:
    return {
        "id": f"case-{index}",
        "bucket": bucket,
        "prefix": "prefix",
        "wrong_prefix": "counter",
        "suffix": " suffix",
        "empty": "empty",
        "answer": "red",
        "wrong_answer": "blue",
    }


def _scored_row(case: int, arm: str, bucket: int = 90) -> dict[str, Any]:
    counterfactual = arm in {"wrong_source", "wrong_native"}
    successful = arm in {"native", "split_native", "mapped"}
    answer = "blue" if counterfactual else ("red" if successful else "blue")
    generated = [7] if answer == "blue" else [1]
    target_input = (
        2
        if arm
        in {"split_native", "mapped", "wrong_source", "source_zero", "target_zero"}
        else 5
    )
    if arm == "no_context":
        target_input = 1
    return {
        "case": f"heldout-{case}",
        "bucket": bucket,
        "arm": arm,
        "answer": answer,
        "gold": "red",
        "counterfactual_gold": "blue",
        "correct": False,  # The scorer must not trust claimed booleans.
        "counterfactual_correct": False,
        "terminated": True,
        "generated_ids": generated,
        "gold_first_token_nll": 0.1,
        "finite_logits": True,
        "source_tokens": 3
        if arm in {"mapped", "wrong_source", "source_zero", "target_zero"}
        else 0,
        "target_prefix_tokens": 3,
        "suffix_tokens": 2,
        "prefix_cache_tokens": 3
        if arm
        in {"split_native", "mapped", "wrong_source", "source_zero", "target_zero"}
        else 0,
        "first_result_cache_tokens": 5,
        "final_cache_tokens": 6,
        "target_input_tokens": target_input,
        "target_context_prefilled": arm in {"native", "split_native", "wrong_native"},
        "target_forward_lengths": [target_input, 1],
        "total_first_logit_ms": 2.0,
        "decode_ms": 1.0,
        "timing_mode": "instrumented_breakdown",
        "stage_ms": {},
    }


def test_evaluate_one_uses_suffix_only_and_distinguishes_both_zero_controls() -> None:
    runtime = TinyRuntime()
    mapped = evaluate_one(runtime, _case(), "mapped", instrument=True)
    assert mapped["answer"] == "red"
    assert mapped["correct"] is True
    assert mapped["terminated"] is True
    assert mapped["target_forward_lengths"] == [2, 1]
    assert mapped["prefix_cache_tokens"] == 3
    assert mapped["first_result_cache_tokens"] == 5
    assert set(mapped["stage_ms"]) >= {
        "tokenize_alignment",
        "source_prefill",
        "inverse_rope_pool",
        "source_to_mapper",
        "learned_translation_and_target_cache",
        "qwen_suffix",
    }

    evaluate_one(runtime, _case(), "source_zero", instrument=False)
    assert runtime.source_zero_flags[-1] is True
    assert bool(
        (runtime.built_content[-1] != 0).any()
    )  # Mapper bias-like output survives.

    evaluate_one(runtime, _case(), "target_zero", instrument=False)
    assert runtime.source_zero_flags[-1] is False
    assert torch.equal(
        runtime.built_content[-1], torch.zeros_like(runtime.built_content[-1])
    )
    assert not runtime.target._forward_pre_hooks


def test_evaluate_flushes_rows_and_mapped_only_is_summary_without_acceptance(
    tmp_path,
) -> None:
    output = tmp_path / "dev.jsonl"
    summary = evaluate(TinyRuntime(), [_case(0), _case(1)], output, arms=("mapped",))
    assert summary["outcome"] == "summary_only"
    assert summary["passed"] is None
    assert summary["acceptance"]["applicable"] is False
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    assert (tmp_path / "dev.summary.json").is_file()
    with pytest.raises(FileExistsError):
        evaluate(TinyRuntime(), [_case(0)], output, arms=("mapped",))


def test_complete_rows_pass_and_scores_are_independently_recomputed() -> None:
    rows = [_scored_row(case, arm) for case in range(20) for arm in ARMS]
    summary = summarize_rows(rows, ARMS)
    assert summary["outcome"] == "pass"
    assert summary["passed"] is True
    assert summary["by_arm"]["native"]["accuracy"] == 1.0
    assert summary["arms"] == summary["by_arm"]
    assert summary["by_bucket"]["90"]["primary_gate"]["passed"] is True
    assert summary["by_arm"]["mapped"]["accuracy"] == 1.0
    assert summary["by_arm"]["wrong_source"]["counterfactual_accuracy"] == 1.0
    assert all(gate["passed"] for gate in summary["acceptance"]["gates"])


def test_one_failed_bucket_cannot_be_masked_by_global_average() -> None:
    rows = [_scored_row(case, arm, 90) for case in range(40) for arm in ARMS]
    rows.extend(_scored_row(100 + case, arm, 256) for case in range(2) for arm in ARMS)
    for row in rows:
        if row["bucket"] == 256 and row["arm"] == "mapped":
            row["answer"] = "blue"
            row["generated_ids"] = [7]
    summary = summarize_rows(rows, ARMS)
    global_gap = next(
        gate
        for gate in summary["acceptance"]["gates"]
        if gate["name"] == "mapped_native_gap"
    )
    assert global_gap["passed"] is True
    assert summary["by_bucket"]["256"]["primary_gate"]["passed"] is False
    assert summary["by_bucket"]["256"]["passed"] is False
    assert summary["passed"] is False


def test_scorer_fails_closed_for_unknown_arm_bad_trace_and_split_mismatch() -> None:
    rows = [_scored_row(case, arm) for case in range(2) for arm in ARMS]
    invalid = [dict(row) for row in rows]
    invalid[0]["arm"] = "invented"
    report = summarize_rows(invalid, ARMS)
    assert report["outcome"] == "invalid_experiment"
    assert any("unknown arm" in error for error in report["validation_errors"])

    bad_trace = [dict(row) for row in rows]
    mapped = next(row for row in bad_trace if row["arm"] == "mapped")
    mapped["target_forward_lengths"] = [3, 2]
    report = summarize_rows(bad_trace, ARMS)
    gate = next(
        gate
        for gate in report["acceptance"]["gates"]
        if gate["name"] == "mapped_forward_trace"
    )
    assert gate["passed"] is False

    split_mismatch = [dict(row) for row in rows]
    split = next(row for row in split_mismatch if row["arm"] == "split_native")
    split["generated_ids"] = [99]
    report = summarize_rows(split_mismatch, ARMS)
    gate = next(
        gate
        for gate in report["acceptance"]["gates"]
        if gate["name"] == "native_split_exact_equality"
    )
    assert gate["passed"] is False


def test_counterfactual_geometry_drift_and_nonfinite_rows_are_rejected() -> None:
    rows = [_scored_row(case, arm) for case in range(2) for arm in ARMS]
    wrong = next(row for row in rows if row["arm"] == "wrong_source")
    wrong["source_tokens"] += 1
    report = summarize_rows(rows, ARMS)
    gate = next(
        gate
        for gate in report["acceptance"]["gates"]
        if gate["name"] == "counterfactual_geometry"
    )
    assert gate["passed"] is False

    rows[0]["gold_first_token_nll"] = float("nan")
    report = summarize_rows(rows, ARMS)
    assert report["outcome"] == "invalid_experiment"
    assert any("finite" in error for error in report["validation_errors"])


def test_paired_benchmark_excludes_warmup_and_never_emits_stage_breakdown(
    tmp_path,
) -> None:
    cases = [_case(index, bucket=90 if index < 3 else 256) for index in range(6)]
    output = tmp_path / "benchmark.jsonl"
    summary = benchmark_native_mapped(
        TinyRuntime(), cases, output, warmup=1, repeats=3, count_per_bucket=2
    )
    assert summary["case_count"] == 4
    assert summary["pair_count"] == 12
    assert summary["warmup_excluded"] == 1
    assert summary["instrumented_breakdown_included"] is False
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 24
    assert {row["timing_mode"] for row in rows} == {"end_to_end_noninstrumented"}
    assert all("stage_ms" not in row for row in rows)


def test_evaluate_one_rejects_counterfactual_token_length_drift() -> None:
    runtime = TinyRuntime()
    runtime.source_tokenizer.encode = lambda text, add_special_tokens=False: (
        [1, 2, 3, 4] if text == "counter" else TinyTokenizer().encode(text)
    )
    with pytest.raises(ValueError, match="source token length"):
        evaluate_one(runtime, _case(), "wrong_source")


@pytest.mark.parametrize("arm", ["wrong_source", "wrong_native"])
def test_unchanged_counterfactual_requires_explicit_opt_in(arm: str) -> None:
    case = {**_case(), "wrong_answer": "red"}
    with pytest.raises(ValueError, match="must differ"):
        evaluate_one(TinyRuntime(), case, arm)
    row = evaluate_one(
        TinyRuntime(), case, arm, allow_unchanged_counterfactual=True
    )
    assert row["counterfactual_answer_changed"] is False
    assert row["unchanged_counterfactual_allowed"] is True
    assert row["correct"] == row["counterfactual_correct"]


def test_evaluate_one_with_tiny_random_transformers() -> None:
    transformers = pytest.importorskip("transformers")
    from router.research.real_kv_transfer.cross_family_multigpu import (
        CrossFamilyMultiGpuRuntime,
    )

    class SpanTokenizer:
        def __init__(self, width: int) -> None:
            self.width = width

        def __call__(
            self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
        ) -> dict[str, Any]:
            assert not add_special_tokens and return_offsets_mapping
            offsets = [
                (start, min(len(text), start + self.width))
                for start in range(0, len(text), self.width)
            ]
            return {
                "input_ids": [3 + index for index in range(len(offsets))],
                "offset_mapping": offsets,
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            return [
                3 + index for index, _ in enumerate(range(0, len(text), self.width))
            ]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return " ".join(str(token) for token in ids)

    torch.manual_seed(12)
    source = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
            eos_token_id=2,
        )
    )
    target = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            eos_token_id=2,
        )
    )
    runtime = CrossFamilyMultiGpuRuntime(
        source,
        target,
        SpanTokenizer(2),
        SpanTokenizer(3),
        source_device="cpu",
        mapper_device="cpu",
        rank=4,
    )
    case = {
        "id": "real-tiny",
        "bucket": 3,
        "prefix": "abcdefghi",
        "wrong_prefix": "ihgfedcba",
        "suffix": "jkl",
        "empty": "mno",
        "answer": "red",
        "wrong_answer": "blue",
    }
    row = evaluate_one(runtime, case, "mapped", max_new_tokens=1, instrument=True)
    assert row["source_tokens"] == 5
    assert row["target_prefix_tokens"] == 3
    assert row["prefix_cache_tokens"] == 3
    assert row["target_forward_lengths"] == [1]
    assert row["finite_logits"] is True
