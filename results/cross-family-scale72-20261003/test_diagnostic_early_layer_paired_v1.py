from __future__ import annotations

import ast
from collections import Counter
import fcntl
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("early_layer_diagnostic", HERE / "diagnostic_early_layer_paired_v1.py")
assert spec and spec.loader
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def cache(offset: int = 0, tokens: int = 2) -> tuple[tuple[Any, Any], ...]:
    return tuple((torch.full((1, 8, tokens, 128), float(index + offset + 1), dtype=torch.bfloat16),
                  torch.full((1, 8, tokens, 128), float(index + offset + 2), dtype=torch.bfloat16))
                 for index in range(80))


class ToyDynamicCache:
    def __init__(self) -> None:
        self.pairs: list[tuple[Any, Any]] = []

    def update(self, key: Any, value: Any, index: int) -> None:
        assert index == len(self.pairs)
        self.pairs.append((key, value))

    def to_legacy_cache(self) -> tuple[tuple[Any, Any], ...]:
        return tuple(self.pairs)


def production_dynamic() -> Any:
    # Execute the real clone helper with only its HF cache container substituted;
    # local tests need torch but do not import unavailable Transformers.
    path = HERE.parents[1] / "research/router/research/real_kv_transfer/cross_family_prefill.py"
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "dynamic")
    scope: dict[str, Any] = {"DynamicCache": ToyDynamicCache}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["dynamic"]


@pytest.mark.parametrize("arm", diagnostic.ARMS + (diagnostic.SWAP_ARM,))
def test_fixed_pair_selection_and_real_production_independent_clones(arm: str) -> None:
    native, mapped, source_zero, original = cache(), cache(100), cache(200), cache(300)
    chosen = diagnostic.select_cache_pairs(native, mapped, source_zero, arm, original[:20])
    first, second = production_dynamic()(chosen), production_dynamic()(chosen)
    for index, (key, value) in enumerate(first.to_legacy_cache()):
        if arm == "native" or (index < 20 and arm not in {"mapped", diagnostic.SWAP_ARM}):
            expected = native[index]
        elif arm == diagnostic.SWAP_ARM and index < 20:
            expected = original[index]
        elif arm == "early20_source_zero":
            expected = source_zero[index]
        elif arm == "early20_only":
            expected = (torch.zeros_like(key), torch.zeros_like(value))
        else:
            expected = mapped[index]
        assert torch.equal(key, expected[0]) and torch.equal(value, expected[1])
        assert key.data_ptr() != chosen[index][0].data_ptr()
        assert value.data_ptr() != chosen[index][1].data_ptr()
        assert key.data_ptr() != second.pairs[index][0].data_ptr()
    first.pairs[0][0].zero_()
    assert second.pairs[0][0].count_nonzero() > 0
    assert native[0][0].count_nonzero() > 0


def test_source_zero_goes_through_mapper_and_builder_without_zeroing_native() -> None:
    flags = []
    features = torch.ones(2, 3)
    bias = torch.full((2, 3), 7.0)

    def predict(value: Any, *, source_zero: bool) -> Any:
        flags.append(("predict", source_zero))
        return (torch.zeros_like(value) if source_zero else value) + bias

    def build(value: Any, *, source_zero: bool) -> Any:
        flags.append(("build", source_zero))
        return value

    runtime = SimpleNamespace(predict_content=predict, build_cache_from_prediction=build)
    result = diagnostic.mapped_cache(runtime, features, source_zero=True)
    assert flags == [("predict", True), ("build", True)]
    assert torch.equal(result, bias) and torch.equal(features, torch.ones_like(features))
    flags.clear()
    assert torch.equal(diagnostic.mapped_cache(runtime, features, source_zero=False), features + bias)
    assert flags == [("predict", False), ("build", False)]


@pytest.mark.parametrize("mutation", ["layers", "shape", "heads", "dtype", "nonfinite", "swap_length", "missing_original"])
def test_geometry_refuses_invalid_caches_and_cross_context_mismatch(mutation: str) -> None:
    native, mapped = cache(), list(cache(100))
    if mutation == "layers":
        mapped.pop()
    elif mutation in {"shape", "heads"}:
        mapped[40] = (mapped[40][0][:, :7] if mutation == "heads" else mapped[40][0][..., :1, :], mapped[40][1])
    elif mutation == "dtype":
        mapped[40] = (mapped[40][0].float(), mapped[40][1])
    elif mutation == "nonfinite":
        mapped[40][0][0, 0, 0, 0] = float("nan")
    with pytest.raises((ValueError, FloatingPointError)):
        if mutation in {"swap_length", "missing_original"}:
            original = cache(tokens=3)[:20] if mutation == "swap_length" else None
            diagnostic.select_cache_pairs(native, mapped, mapped, diagnostic.SWAP_ARM, original)
        else:
            diagnostic.validate_cache_pair(native, mapped)


def fixture_product() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases, rows = [], []
    for bucket in diagnostic.LENGTHS:
        for index in range(64):
            case_id = f"{bucket}-{index}"
            cases.append({"id": case_id, "bucket": bucket})
            for context, arms in [(context, diagnostic.ARMS) for context in diagnostic.CONTEXTS] + [
                    (diagnostic.SWAP_CONTEXT, (diagnostic.SWAP_ARM,))]:
                for arm in arms:
                    correct = arm != "mapped"
                    rows.append({"case": case_id, "bucket": bucket, "context": context, "arm": arm,
                                 "correct": correct, "original_correct": correct, "swapped_correct": correct,
                                 "finite_logits": True, "reference_parity": True if arm in {"native", "mapped"} else None})
    return cases, rows


def test_exact_2816_product_and_per_length_rescues_and_regressions() -> None:
    cases, rows = fixture_product()
    summary = diagnostic.summarize(rows, cases)
    assert len(rows) == 2816 and len(summary["groups"]) == 44
    assert len(summary["mapped_baseline_outcomes"]) == 24
    assert summary["mapped_baseline_outcomes"]["8192/swapped/early20"]["rescues"] == 64
    for row in rows:
        if row["case"] == "8192-0" and row["context"] == "swapped":
            row["correct"] = row["arm"] == "mapped"
    counts = diagnostic.summarize(rows, cases)["mapped_baseline_outcomes"]["8192/swapped/early20"]
    assert counts["rescues"] == 63 and counts["regressions"] == 1


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "swap_duplicate", "context", "bucket", "boolean", "parity", "case_duplicate"])
def test_complete_product_refuses_omissions_replacements_and_wrong_fields(mutation: str) -> None:
    cases, rows = fixture_product()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[1] = dict(rows[0])
    elif mutation == "swap_duplicate":
        swaps = [index for index, row in enumerate(rows) if row["arm"] == diagnostic.SWAP_ARM]
        rows[swaps[1]] = dict(rows[swaps[0]])
    elif mutation == "context":
        rows[0]["context"] = "swapped"
    elif mutation == "bucket":
        rows[0]["bucket"] = 2048
    elif mutation == "boolean":
        rows[0]["correct"] = 1
    elif mutation == "parity":
        rows[0]["reference_parity"] = False
    else:
        cases[1] = dict(cases[0])
    with pytest.raises(ValueError):
        diagnostic.summarize(rows, cases)


def reference_fixture() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases, _ = fixture_product()
    rows = []
    for case in cases:
        for arm, count in {"native": 3, "sparse": 3, "dense": 3, "split_native": 1, "wrong_native": 1,
                           "wrong_source": 1, "source_zero": 1, "target_zero": 1, "no_context": 1}.items():
            rows.extend({"case": case["id"], "bucket": case["bucket"], "arm": arm, "repeat": repeat,
                         "checkpoint_sha256": diagnostic.CHECKPOINT_SHA256, "generated_ids": [3], "terminated": True}
                        for repeat in range(count))
    return cases, rows


@pytest.mark.parametrize("mutation", [None, "repeat_drift", "split_drift", "duplicate", "checkpoint", "termination_type"])
def test_exact_baseline_product_and_repeat_native_split_parity(mutation: str | None) -> None:
    cases, rows = reference_fixture()
    if mutation is None:
        assert len(diagnostic.reference_index(cases, rows)) == 1024
        return
    if mutation == "repeat_drift":
        rows[1]["generated_ids"] = [4]
    elif mutation == "split_drift":
        next(row for row in rows if row["arm"] == "split_native")["generated_ids"] = [4]
    elif mutation == "duplicate":
        rows[-1] = dict(rows[0])
    elif mutation == "checkpoint":
        rows[0]["checkpoint_sha256"] = "0" * 64
    else:
        rows[0]["terminated"] = 1
    with pytest.raises(ValueError):
        diagnostic.reference_index(cases, rows)


def toy_runtime(sequence: list[int]) -> Any:
    calls = []

    def target(*, input_ids: Any, past_key_values: Any, **_kwargs: Any) -> Any:
        calls.append(int(input_ids.shape[-1]))
        for index, (key, value) in enumerate(past_key_values.pairs):
            extension = torch.zeros((1, 8, input_ids.shape[-1], 128), dtype=key.dtype)
            past_key_values.pairs[index] = (torch.cat((key, extension), dim=2), torch.cat((value, extension), dim=2))
        logits = torch.zeros(1, 1, 12)
        logits[0, 0, sequence[min(len(calls) - 1, len(sequence) - 1)]] = 4.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    target.generation_config = SimpleNamespace(eos_token_id=[9])  # type: ignore[attr-defined]
    tokenizer = SimpleNamespace(encode=lambda text, **_: [3 if text == "blue" else 4],
                                decode=lambda ids, **_: " ".join("blue" if token == 3 else "red" for token in ids))
    return SimpleNamespace(target=target, target_ids=lambda _: torch.tensor([[5, 6]]),
                           target_tokenizer=tokenizer, calls=calls)


@pytest.mark.parametrize("sequence,terminated,eos,generated", [([3, 9], True, 9, [3]), ([9], True, 9, []), ([3], False, None, [3] * 8)])
def test_decoder_scores_both_answers_actual_eos_and_exact_cache_growth(sequence: list[int], terminated: bool,
                                                                     eos: int | None, generated: list[int]) -> None:
    runtime = toy_runtime(sequence)
    result = diagnostic.decode_from_cache(runtime, production_dynamic()(cache()), "suffix", "blue", "red")
    assert result["generated_ids"] == generated and result["terminated"] is terminated
    assert result["terminal_eos_id"] == eos
    assert result["target_forward_lengths"] == runtime.calls
    assert result["first_result_cache_tokens"] == 4
    assert result["final_cache_tokens"] == 2 + sum(runtime.calls)
    assert result["original_correct"] is (generated == [3] and terminated)
    assert result["swapped_correct"] is False
    assert result["finite_logits"] is True
    if sequence[0] == 3:
        assert result["original_first_token_nll"] < result["swapped_first_token_nll"]


def test_baseline_drift_is_saved_before_refusal(tmp_path: Path) -> None:
    case = {"id": "case", "bucket": 1024, "answer": "blue", "wrong_answer": "red"}
    decoded = {"generated_ids": [4], "terminated": True, "original_correct": False, "swapped_correct": True,
               "original_first_token_nll": 2.0, "swapped_first_token_nll": 0.1}
    with pytest.raises(ValueError, match="reference parity"):
        diagnostic.write_decoded_row(tmp_path, case, "original", "mapped", decoded, {},
                                     {("case", "original", "mapped"): ((3,), True)})
    row = json.loads((tmp_path / "rows.jsonl").read_text())
    assert row["generated_ids"] == [4] and row["reference_parity"] is False


@pytest.mark.parametrize("held", [True, False])
def test_inherited_campaign_lock_must_already_be_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: bool) -> None:
    with (tmp_path / "h100-campaign.lock").open("a+") as lock:
        monkeypatch.setenv("EARLY_LAYER_PAIRED_LOCK_FD", str(lock.fileno()))
        if held:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            diagnostic.require_inherited_lock(tmp_path)
        else:
            with pytest.raises(RuntimeError, match="not held"):
                diagnostic.require_inherited_lock(tmp_path)


def test_final_attempt_refused_without_reading_payload(tmp_path: Path) -> None:
    path = tmp_path / diagnostic.EVALUATION / "final"
    path.mkdir(parents=True)
    with pytest.raises(ValueError, match="final attempt"):
        diagnostic.require_no_final(tmp_path)


def test_real_frozen_metadata_pins_and_complete_reference_rows() -> None:
    assert diagnostic.sha(HERE / "early-layer-paired-policy-v1.json") == diagnostic.POLICY_SHA256
    assert diagnostic.sha(HERE / "dev-next-iteration-analysis-v14.md") == diagnostic.PLAN_SHA256
    audit_path = HERE / "remote-evidence" / diagnostic.EVALUATION / "independent-development-validation.json"
    assert diagnostic.sha(audit_path) == diagnostic.AUDIT_SHA256
    for name, digest in diagnostic.EVALUATION_FILES.items():
        assert diagnostic.sha(HERE / name) == digest
    rows = diagnostic.jsonl(audit_path.parent / "development/paired-rows.jsonl")
    case_map = {row["case"]: row["bucket"] for row in rows}
    cases = [{"id": case, "bucket": bucket} for case, bucket in case_map.items()]
    assert Counter(case_map.values()) == Counter({length: 64 for length in diagnostic.LENGTHS})
    assert len(diagnostic.reference_index(cases, rows)) == 1024
