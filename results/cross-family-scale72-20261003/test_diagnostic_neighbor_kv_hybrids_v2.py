from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "neighbor_kv_hybrid_diagnostic",
    HERE / "diagnostic_neighbor_kv_hybrids_v2.py",
)
assert spec and spec.loader
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def caches() -> tuple[tuple[tuple[Any, Any], ...], tuple[tuple[Any, Any], ...]]:
    native = tuple(
        (torch.full((1, 2, 5, 4), float(layer)),
         torch.full((1, 2, 5, 4), float(layer + 10)))
        for layer in range(3)
    )
    mapped = tuple(
        (torch.full((1, 2, 5, 4), float(layer + 20)),
         torch.full((1, 2, 5, 4), float(layer + 30)))
        for layer in range(3)
    )
    return native, mapped


def test_hybrid_cache_selects_and_clones_k_and_v() -> None:
    native, mapped = caches()
    hybrid = diagnostic.hybrid_legacy_cache(
        native, mapped, key_source="native", value_source="mapped"
    )
    assert len(hybrid) == 3
    for index, (key, value) in enumerate(hybrid):
        assert torch.equal(key, native[index][0])
        assert torch.equal(value, mapped[index][1])
        assert key.data_ptr() != native[index][0].data_ptr()
        assert value.data_ptr() != mapped[index][1].data_ptr()
    hybrid[0][0].add_(100)
    assert not torch.equal(hybrid[0][0], native[0][0])


def test_cache_geometry_rejects_shape_dtype_and_nonfinite_mutations() -> None:
    native, mapped = caches()
    geometry = diagnostic.validate_cache_pair(native, mapped)
    assert geometry == {
        "layers": 3, "tokens": 5, "key_shape": [1, 2, 5, 4],
        "value_shape": [1, 2, 5, 4], "dtype": "torch.float32",
    }
    bad_shape = list(mapped)
    bad_shape[1] = (bad_shape[1][0][..., :-1, :], bad_shape[1][1])
    with pytest.raises(ValueError, match="shape differs"):
        diagnostic.validate_cache_pair(native, tuple(bad_shape))
    bad_dtype = list(mapped)
    bad_dtype[1] = (bad_dtype[1][0].double(), bad_dtype[1][1])
    with pytest.raises(ValueError, match="dtype differs"):
        diagnostic.validate_cache_pair(native, tuple(bad_dtype))
    bad_finite = list(mapped)
    key = bad_finite[0][0].clone()
    key[0, 0, 0, 0] = float("nan")
    bad_finite[0] = (key, bad_finite[0][1])
    with pytest.raises(FloatingPointError, match="nonfinite"):
        diagnostic.validate_cache_pair(native, tuple(bad_finite))


def test_reference_index_requires_native_split_and_repeat_parity() -> None:
    cases = [{"id": "case"}]
    behavior = {"generated_ids": [1, 2], "terminated": True}
    rows = [
        {"case": "case", "arm": arm, **behavior}
        for arm in ("native", "split_native", "wrong_native", "wrong_source")
    ] + [
        {"case": "case", "arm": "sparse", **behavior} for _ in range(3)
    ]
    index = diagnostic.reference_index(cases, rows)
    assert len(index) == 4
    assert index[("case", "original", "native")] == ((1, 2), True)
    rows[1]["generated_ids"] = [3]
    with pytest.raises(ValueError, match="native and split-native"):
        diagnostic.reference_index(cases, rows)
    rows[1]["generated_ids"] = [1, 2]
    rows[-1]["terminated"] = False
    with pytest.raises(ValueError, match="across repeats"):
        diagnostic.reference_index(cases, rows)


def complete_product() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases = []
    rows = []
    for bucket in diagnostic.LENGTHS:
        for case_index in range(64):
            cases.append({"id": f"{bucket}-{case_index}", "bucket": bucket})
            for context in diagnostic.CONTEXTS:
                for arm in diagnostic.ARMS:
                    rows.append({
                        "case": f"{bucket}-{case_index}", "bucket": bucket,
                        "context": context, "arm": arm,
                        "correct": arm != "mapped_k_mapped_v",
                        "reference_parity": arm in {
                            "native_k_native_v", "mapped_k_mapped_v"
                        },
                    })
    return cases, rows


def test_summary_requires_complete_balanced_product_and_counts_rescues() -> None:
    cases, rows = complete_product()
    result = diagnostic.summarize(rows, cases)
    assert len(result["groups"]) == 32
    assert result["conditional_outcomes"]["native_k_mapped_v_conditional_rescue"] == 512
    assert result["conditional_outcomes"]["mapped_k_native_v_conditional_rescue"] == 512
    with pytest.raises(ValueError, match="request count"):
        diagnostic.summarize(rows[:-1], cases)


def test_summary_rejects_duplicate_case_context_replacing_missing_product() -> None:
    cases, rows = complete_product()
    for row in rows:
        if row["case"] == "1024-1" and row["context"] == "original":
            row["case"] = "1024-0"
    # Every bucket/context/arm count is still 64; uniqueness must catch this.
    with pytest.raises(ValueError, match="duplicate"):
        diagnostic.summarize(rows, cases)


def test_summary_rejects_duplicate_arm_replacing_missing_arm() -> None:
    cases, rows = complete_product()
    rows[1] = dict(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        diagnostic.summarize(rows, cases)


def test_summary_rejects_swapped_context_replacing_original_context() -> None:
    cases, rows = complete_product()
    for row in rows:
        if row["case"] == "1024-0":
            row["context"] = "swapped"
    with pytest.raises(ValueError, match="duplicate"):
        diagnostic.summarize(rows, cases)


@pytest.mark.parametrize("field,value", [
    ("case", "unknown-case"), ("context", "unknown-context"),
    ("arm", "unknown-arm"), ("bucket", 2048),
])
def test_summary_rejects_rows_outside_frozen_product(field: str, value: Any) -> None:
    cases, rows = complete_product()
    rows[0][field] = value
    with pytest.raises(ValueError, match="frozen case product"):
        diagnostic.summarize(rows, cases)


@pytest.mark.parametrize("mutation", ["duplicate", "wrong-bucket", "unbalanced"])
def test_summary_rejects_malformed_expected_cases(mutation: str) -> None:
    cases, rows = complete_product()
    if mutation == "duplicate":
        cases[1] = dict(cases[0])
    else:
        cases[0]["bucket"] = 1234 if mutation == "wrong-bucket" else 2048
    with pytest.raises(ValueError, match="expected cases"):
        diagnostic.summarize(rows, cases)


@pytest.mark.parametrize("tokens,expected_ids,expected_eos", [
    ([2, 9], [2], 9), ([8], [], 8), ([2] * 8, [2] * 8, None),
])
def test_decode_records_observed_terminal_eos(
    tokens: list[int], expected_ids: list[int], expected_eos: int | None,
) -> None:
    class Target:
        generation_config = SimpleNamespace(eos_token_id=[8, 9])

        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, **kwargs: Any) -> Any:
            logits = torch.zeros((1, 1, 10))
            logits[0, 0, tokens[self.calls]] = 10
            self.calls += 1
            return SimpleNamespace(logits=logits, past_key_values=kwargs["past_key_values"])

    target = Target()
    runtime = SimpleNamespace(
        target=target,
        target_ids=lambda suffix: torch.tensor([[1]]),
        target_tokenizer=SimpleNamespace(
            encode=lambda text, **kwargs: [2],
            decode=lambda ids, **kwargs: "answer" if ids == [2] else "",
        ),
    )
    row = diagnostic.decode_from_cache(runtime, object(), "suffix", "answer")
    assert row["generated_ids"] == expected_ids
    assert row["terminal_eos_id"] == expected_eos
    assert row["terminated"] is (expected_eos is not None)
    assert target.calls == len(tokens)


def test_arm_sources_rejects_unknown_arm() -> None:
    assert diagnostic.arm_sources("native_k_mapped_v") == ("native", "mapped")
    with pytest.raises(ValueError, match="unknown hybrid"):
        diagnostic.arm_sources("invented")
