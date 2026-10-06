from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "neighbor_kv_hybrid_diagnostic",
    HERE / "diagnostic_neighbor_kv_hybrids_v1.py",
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


def test_summary_requires_complete_balanced_product_and_counts_rescues() -> None:
    rows = []
    for bucket in diagnostic.LENGTHS:
        for case_index in range(64):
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
    result = diagnostic.summarize(rows)
    assert len(result["groups"]) == 32
    assert result["conditional_outcomes"]["native_k_mapped_v_conditional_rescue"] == 512
    assert result["conditional_outcomes"]["mapped_k_native_v_conditional_rescue"] == 512
    with pytest.raises(ValueError, match="request count"):
        diagnostic.summarize(rows[:-1])


def test_arm_sources_rejects_unknown_arm() -> None:
    assert diagnostic.arm_sources("native_k_mapped_v") == ("native", "mapped")
    with pytest.raises(ValueError, match="unknown hybrid"):
        diagnostic.arm_sources("invented")

