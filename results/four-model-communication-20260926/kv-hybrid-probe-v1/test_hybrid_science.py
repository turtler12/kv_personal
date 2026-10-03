from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import hybrid_science


ROOT = Path(__file__).resolve().parents[1] / "counterfactual-logit-diagnostic"


@pytest.fixture(scope="module")
def cache_tools() -> Any:
    name = "hybrid_test_runtime_cache"
    specification = importlib.util.spec_from_file_location(name, ROOT / "runtime_cache.py")
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def _selection() -> dict[str, Any]:
    cases = []
    for category in reversed(hybrid_science.CATEGORY_ORDER):
        for suffix in ("z", "b", "a"):
            cases.append({"id": f"{category}-{suffix}", "category": category, "outcome": suffix})
    return {"cases": cases}


def _parent(kind: str, fill: str) -> dict[str, str]:
    return {
        "kind": kind,
        "artifact_sha256": fill * 64,
        "prefix_sha256": fill * 64,
        "component_sha256": fill * 64,
    }


def _provenance(arm: str) -> dict[str, Any]:
    key_kind, value_kind = {
        "oracle_native_k_mapped_v": ("split_native", "mapped"),
        "oracle_mapped_k_native_v": ("mapped", "split_native"),
    }[arm]
    return {
        "case_id": "case-a",
        "variant": "original",
        "kind": "oracle_hybrid",
        "arm": arm,
        "target_identity": "target@revision",
        "geometry_sha256": "g" * 64,
        "prefix_ids_sha256": "p" * 64,
        "components": {
            "key_parent": _parent(key_kind, "a"),
            "value_parent": _parent(value_kind, "b"),
        },
    }


def test_selection_is_fixed_sorted_and_does_not_read_outcomes() -> None:
    selected = hybrid_science.select_cases(_selection())
    assert [item["id"] for item in selected] == [
        f"{category}-{suffix}"
        for category in hybrid_science.CATEGORY_ORDER
        for suffix in ("a", "b")
    ]
    altered = _selection()
    for item in altered["cases"]:
        item["outcome"] = "changed"
    assert [item["id"] for item in hybrid_science.select_cases(altered)] == [
        item["id"] for item in selected
    ]
    altered["cases"] = [
        item for item in altered["cases"] if item["category"] != "comparison" or item["id"].endswith("-a")
    ]
    with pytest.raises(hybrid_science.HybridScienceError, match="lacks two comparison"):
        hybrid_science.select_cases(altered)


@pytest.mark.parametrize(
    ("arm", "expected_key", "expected_value"),
    [
        ("oracle_native_k_mapped_v", 1.0, 4.0),
        ("oracle_mapped_k_native_v", 3.0, 2.0),
    ],
)
def test_hybrid_artifact_isolates_components_and_clones(
    cache_tools: Any, arm: str, expected_key: float, expected_value: float
) -> None:
    native = (torch.full((1, 2, 3, 4), 1.0), torch.full((1, 2, 3, 4), 2.0))
    mapped = (torch.full((1, 2, 3, 4), 3.0), torch.full((1, 2, 3, 4), 4.0))
    pairs = (native[0], mapped[1]) if "native_k" in arm else (mapped[0], native[1])
    artifact_type = hybrid_science.hybrid_cache_artifact_class(cache_tools)
    artifact = artifact_type([pairs], provenance=_provenance(arm), artifact_id=f"artifact-{arm}")

    pairs[0].add_(100)
    first_id, first = artifact.new_cache("cpu")
    first_key, first_value = first.to_legacy_cache()[0]
    assert first_id.startswith("fresh-cache-")
    assert torch.all(first_key == expected_key)
    assert torch.all(first_value == expected_value)
    first_key.add_(50)
    _, second = artifact.new_cache("cpu")
    second_key, second_value = second.to_legacy_cache()[0]
    assert torch.all(second_key == expected_key)
    assert torch.all(second_value == expected_value)
    assert artifact.provenance["kind"] == "oracle_hybrid"
    assert artifact.descriptor["dtype"] == "torch.float32"


def test_hybrid_artifact_rejects_wrong_dtype_shape_provenance_and_mutation(
    cache_tools: Any,
) -> None:
    hybrid_arm = "oracle_native_k_mapped_v"
    artifact_type = hybrid_science.hybrid_cache_artifact_class(cache_tools)
    key = torch.ones(1, 1, 2, 3)
    value = torch.ones_like(key)
    with pytest.raises(hybrid_science.HybridScienceError, match="float32"):
        artifact_type([(key.half(), value.half())], provenance=_provenance(hybrid_arm))
    with pytest.raises(hybrid_science.HybridScienceError, match="rank-four shape"):
        artifact_type([(key, value[..., :2])], provenance=_provenance(hybrid_arm))
    wrong = _provenance(hybrid_arm)
    wrong["components"]["key_parent"]["kind"] = "mapped"
    with pytest.raises(hybrid_science.HybridScienceError, match="key_parent provenance"):
        artifact_type([(key, value)], provenance=wrong)
    artifact = artifact_type([(key, value)], provenance=_provenance(hybrid_arm))
    artifact._pairs[0][0].add_(1)
    with pytest.raises(ValueError, match="stored cache artifact mutated"):
        artifact.new_cache("cpu")


def test_component_spool_detects_file_and_metadata_mutation(
    cache_tools: Any, tmp_path: Path
) -> None:
    tensors = (torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4),)
    parent = {"artifact_sha256": "a" * 64, "prefix_sha256": "b" * 64}
    record = hybrid_science._save_component(
        tmp_path / "keys.pt",
        tensors,
        component="key",
        parent=parent,
        kind="split_native",
        cache_tools=cache_tools,
        committed_bytes=0,
    )
    loaded = hybrid_science._load_component(record, cache_tools)
    torch.testing.assert_close(loaded[0], tensors[0])
    changed = copy.deepcopy(record)
    changed["metadata"]["kind"] = "mapped"
    with pytest.raises(hybrid_science.HybridScienceError, match="metadata changed"):
        hybrid_science._load_component(changed, cache_tools)
    with Path(record["path"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(hybrid_science.HybridScienceError, match="missing or changed"):
        hybrid_science._load_component(record, cache_tools)


def _baseline_row() -> dict[str, Any]:
    return {
        "case_id": "case-a",
        "category": "lookup",
        "variant": "original",
        "arm": "mapped",
        "teacher_scores": {
            "original": {"ids": [1, 32007], "token_logps": [-0.2, -0.1], "mean_logp": -0.15},
            "counterfactual": {"ids": [2, 32007], "token_logps": [-0.4, -0.2], "mean_logp": -0.3},
        },
        "generation": {
            "content_ids": [1],
            "actual_stop_token_id": 32007,
            "recorded_exact": True,
            "recorded_eos": True,
        },
    }


def test_baseline_replay_tolerances_and_failures() -> None:
    expected = _baseline_row()
    observed = copy.deepcopy(expected)
    observed["teacher_scores"]["original"]["token_logps"][0] += 0.005
    observed["teacher_scores"]["original"]["mean_logp"] += 0.005
    evidence = hybrid_science.validate_baseline_replay(observed, expected)
    assert evidence["teacher_logp_max_abs"] == pytest.approx(0.005)
    assert evidence["preference_d_abs"] == pytest.approx(0.005)

    bad = copy.deepcopy(expected)
    bad["teacher_scores"]["original"]["token_logps"][0] += 0.011
    with pytest.raises(hybrid_science.HybridScienceError, match="teacher tolerance"):
        hybrid_science.validate_baseline_replay(bad, expected)
    bad = copy.deepcopy(expected)
    bad["teacher_scores"]["original"]["ids"] = [9, 32007]
    with pytest.raises(hybrid_science.HybridScienceError, match="teacher IDs"):
        hybrid_science.validate_baseline_replay(bad, expected)
    bad = copy.deepcopy(expected)
    bad["generation"]["actual_stop_token_id"] = 32001
    with pytest.raises(hybrid_science.HybridScienceError, match="generation differs"):
        hybrid_science.validate_baseline_replay(bad, expected)


def test_hybrid_row_uses_oracle_trace_without_source_only_claim() -> None:
    class Measurements:
        @staticmethod
        def _teacher_score(_runtime: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            content = list(kwargs["content_ids"])
            execution = {
                "trace": {
                    "source_only": False,
                    "prefix_tokens_forwarded": 0,
                    "cache_present": True,
                }
            }
            return {"content_ids": content, "mean_logp": -0.1}, execution

        @staticmethod
        def _greedy_generation(_runtime: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            return {
                "content_ids": list(kwargs["expected_content"]),
                "actual_stop_token_id": 32007,
            }, {"trace": {"source_only": False, "prefix_tokens_forwarded": 0, "cache_present": True}}

    token_case = {
        "case_id": "case-a",
        "category": "lookup",
        "geometry": {"original": {"target": {"prefix_ids": [1, 2], "prefix_token_count": 2}}},
        "suffix": {"ids": [3], "sha256": "s" * 64},
        "gold": {
            "original": {"content_ids": [4]},
            "counterfactual": {"content_ids": [5]},
        },
    }
    provenance = _provenance("oracle_native_k_mapped_v")
    descriptor_body = {
            "artifact_id": "hybrid",
            "prefix_sha256": "b" * 64,
            "prefix_length": 2,
            "layer_count": 1,
            "bytes": 32,
            "dtype": "torch.float32",
            "shapes": [[1, 1, 2, 2]],
            "provenance": provenance,
        }
    artifact = SimpleNamespace(
        descriptor={
            **descriptor_body,
            "artifact_sha256": __import__("hashlib").sha256(
                hybrid_science._canonical_bytes(descriptor_body)
            ).hexdigest(),
        }
    )
    components = provenance["components"]
    prefill = {
        "source_only": False,
        "prefix_tokens_forwarded": 2,
        "used_native_prefix": True,
        "produced_artifact": {
            "artifact_sha256": components["key_parent"]["artifact_sha256"],
            "prefix_sha256": components["key_parent"]["prefix_sha256"],
        },
    }
    row = hybrid_science._hybrid_row(
        SimpleNamespace(),
        Measurements,
        token_case,
        "original",
        "oracle_native_k_mapped_v",
        artifact,
        components,
        prefill,
        {"device": "cpu"},
    )
    assert set(row) == {
        "schema", "inventory", "case_id", "category", "variant", "arm",
        "teacher_scores", "generation", "executions", "suffix", "geometry",
        "runtime_provenance", "row_cache_artifact", "component_provenance",
        "native_prefill_trace", "uses_native_target_cache", "source_only",
        "quality_certified", "promotion_allowed", "training_allowed",
    }
    assert row["inventory"] == "oracle"
    assert row["source_only"] is False
    assert row["uses_native_target_cache"] is True
    committed = dict(row["row_cache_artifact"])
    digest = committed.pop("artifact_sha256")
    assert digest == __import__("hashlib").sha256(
        hybrid_science._canonical_bytes(committed)
    ).hexdigest()
    assert committed["provenance"]["components"] == row["component_provenance"]
    assert all(execution["trace"]["source_only"] is False for execution in row["executions"].values())
    assert row["native_prefill_trace"] == prefill
    wrong_prefill = copy.deepcopy(prefill)
    wrong_prefill["produced_artifact"]["prefix_sha256"] = "c" * 64
    with pytest.raises(hybrid_science.HybridScienceError, match="native prefill artifact"):
        hybrid_science._hybrid_row(
            SimpleNamespace(), Measurements, token_case, "original",
            "oracle_native_k_mapped_v", artifact, components, wrong_prefill,
            {"device": "cpu"},
        )
