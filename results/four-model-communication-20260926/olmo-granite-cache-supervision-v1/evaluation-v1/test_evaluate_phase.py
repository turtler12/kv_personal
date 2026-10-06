from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


phase = load(HERE / "evaluate_phase.py", "cache_supervision_evaluate_phase")
compare = load(HERE / "compare_cache_supervision.py", "cache_supervision_compare")


def binding(path: Path) -> dict[str, Any]:
    return phase.binding(path)


def write_json(path: Path, value: dict[str, Any]) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True))
    return binding(path)


def manifest(device: str = "cpu") -> dict[str, Any]:
    row = {
        "name": "weight",
        "shape": [1],
        "count": 1,
        "dtype": "torch.float32",
        "device": device,
        "native_sha256": "a" * 64,
        "finite": True,
    }
    core = {"tensor_count": 1, "finite": True, "tensors": [row]}
    return {**core, "manifest_sha256": phase.canonical(core)}


def metadata(
    *, schema: str, label: str, objective: str | None, checkpoint: dict[str, Any]
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema": schema,
        "label": label,
        "step": 0 if objective is None else 2048,
        "dimensions": dict(phase.DIMENSIONS),
        "mapping": "primary_monotone",
        "seed": phase.SEED,
        "checkpoint": checkpoint,
        "adapter_manifest": manifest(),
        **phase.FLAGS,
    }
    if objective is None:
        value["mapping_values"] = list(range(32)) + [31] * 8
    else:
        value["objective"] = objective
    return value


def test_fixed_h100_contract_and_exact_candidates() -> None:
    assert phase.CONFIG_SCHEMA == "olmo-granite-cache-supervision-evaluation-config/v1"
    assert phase.RESULT_SCHEMA == "olmo-granite-cache-supervision-evaluation-result/v1"
    assert phase.LABELS == (
        "pure_kl_primary_monotone",
        "kl_cache_primary_monotone",
    )
    assert phase.DIMENSIONS == {
        "source_layers": 32,
        "source_width": 8192,
        "target_layers": 40,
        "target_width": 2048,
        "rank": 256,
        "residual_rank": 64,
    }
    assert {
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "reference_training_acceptance",
        "reference_evaluation_comparison",
        "seeded_untrained_control_proof",
    } <= phase.TOP_KEYS
    assert "data" not in phase.TOP_KEYS and "fit_result" not in phase.TOP_KEYS


def test_checkpoint_metadata_is_primary_map_and_objective_specific(tmp_path: Path) -> None:
    checkpoint = {"path": "/remote/endpoint.pt", "bytes": 7, "sha256": "b" * 64}
    cases = (
        (
            "pure_kl_primary_monotone",
            "olmo-granite-selected-layer-training-checkpoint/v1",
            "endpoint-primary-monotone-02048",
            "pure_kl",
        ),
        (
            "kl_cache_primary_monotone",
            "olmo-granite-cache-supervision-training-checkpoint/v1",
            "endpoint-primary-monotone-kl-cache-02048",
            "kl_cache",
        ),
        (
            "seeded_untrained",
            "olmo-granite-selected-layer-initialization-checkpoint/v1",
            "seeded-untrained",
            None,
        ),
    )
    for key, schema, label, objective in cases:
        record = metadata(
            schema=schema, label=label, objective=objective, checkpoint=checkpoint
        )
        config = {
            f"{key}_checkpoint": checkpoint,
            f"{key}_metadata": write_json(tmp_path / f"{key}.json", record),
        }
        assert phase.validate_checkpoint_metadata(
            config,
            f"{key}_checkpoint",
            f"{key}_metadata",
            schema,
            label,
            objective,
        )["mapping"] == "primary_monotone"
        record["mapping"] = "normalized_depth"
        config[f"{key}_metadata"] = write_json(
            tmp_path / f"bad-{key}.json", record
        )
        with pytest.raises(phase.EvaluationPhaseError, match="lineage"):
            phase.validate_checkpoint_metadata(
                config,
                f"{key}_checkpoint",
                f"{key}_metadata",
                schema,
                label,
                objective,
            )


def test_actual_reference_and_seeded_metadata_match_frozen_contract() -> None:
    selected = HERE.parent.parent / "olmo-granite-selected-layer-comparison-v1"
    code = selected / "evaluation-v1/upload-v1"
    for key, filename, schema, label, objective in (
        (
            "pure_kl_primary_monotone",
            "primary_monotone_metadata.json",
            "olmo-granite-selected-layer-training-checkpoint/v1",
            "endpoint-primary-monotone-02048",
            "pure_kl",
        ),
        (
            "seeded_untrained",
            "primary_monotone_seeded_metadata.json",
            "olmo-granite-selected-layer-initialization-checkpoint/v1",
            "seeded-untrained",
            None,
        ),
    ):
        path = code / filename
        value = json.loads(path.read_text())
        config = {
            f"{key}_checkpoint": value["checkpoint"],
            f"{key}_metadata": binding(path),
        }
        assert phase.validate_checkpoint_metadata(
            config,
            f"{key}_checkpoint",
            f"{key}_metadata",
            schema,
            label,
            objective,
        )["mapping"] == "primary_monotone"
    proof = json.loads(
        (code / "primary_monotone_seeded_control_proof.json").read_text()
    )
    assert proof["storage_aliased"] is False
    assert proof["original_normalization_preserved"] is True
    assert proof["mapping_sha256"] == (
        "66601e8fdf7a5d3b13538c491d2ae7dc8caded580397bbc77090ad52a42c00f5"
    )


def test_load_source_accepts_only_bound_fp32_olmo_capture(tmp_path: Path) -> None:
    source = torch.zeros((32, 3, 8192), dtype=torch.float32)
    payload = {
        "schema": "olmo-granite-cache-supervision-source-capture/v1",
        "case_id": "dev-1",
        "article_sha256": "c" * 64,
        "source_geometry": {"tokens": 3},
        "prefix_ids": [1, 2, 3],
        "source": source,
    }
    path = tmp_path / "source.pt"
    torch.save(payload, path)
    record = {
        "case_id": "dev-1",
        "article_sha256": "c" * 64,
        "source_geometry": {"tokens": 3},
        "prefix_ids_sha256": phase.canonical([1, 2, 3]),
        "shape": [32, 3, 8192],
        "dtype": "torch.float32",
        "file": binding(path),
        "stat_identity": phase.stat_identity(path),
    }
    assert phase.load_source(record, torch)["case_id"] == "dev-1"
    record["shape"] = [32, 4, 8192]
    with pytest.raises(phase.EvaluationPhaseError, match="source payload"):
        phase.load_source(record, torch)


def raw_row(targets: list[int]) -> dict[str, Any]:
    arms = {}
    for name in compare.ARMS:
        evidence = {
            "suffix_proof": {
                "execution_kind": "cached_suffix",
                "scored_tokens": 64,
                "input_tokens": 64,
                "prefix_tokens": 128,
                "target_ids": targets,
                "target_ids_sha256": phase.canonical([targets]),
            }
        }
        arms[name] = {
            "metrics": {
                "kl_native_to_arm": 0.0 if name == "native_cached" else 0.2,
                "nll_delta": 0.01,
            },
            **evidence,
        }
    arms["native_cached"]["parity"] = {
        "passed": True,
        "kl": 0.0,
        "nll_delta": 0.0,
        "argmax_matches": 64,
    }
    return {"case_id": "dev-1", "article_sha256": "d" * 64, "arms": arms}


def test_normalized_row_matches_frozen_comparator_digest_domains() -> None:
    targets = list(range(64))
    row = phase.normalized_row(raw_row(targets), "approximately-256")
    row.update(
        {
            "candidate": "pure_kl_primary_monotone",
            "granite_prefix_quantile_stratum": "q1",
            "native_reference": {"path": "/remote/native.pt", "bytes": 1, "sha256": "e" * 64},
        }
    )
    expected = {
        "case_id": "dev-1",
        "article_sha256": "d" * 64,
        "bucket": "approximately-256",
        "quartile": "q1",
        "target_ids_sha256": phase.canonical(targets),
    }
    compare._validate_row(row, expected, "pure_kl_primary_monotone")
    row["arms"]["mapped_correct_source"]["evidence"]["suffix_proof"][
        "target_ids_sha256"
    ] = phase.canonical(targets)
    with pytest.raises(compare.ComparisonError, match="suffix proof"):
        compare._validate_row(row, expected, "pure_kl_primary_monotone")


class FakeAdapter:
    def to(self, *_args: Any, **_kwargs: Any) -> "FakeAdapter":
        return self


def test_candidate_dispatch_loads_one_shared_seeded_control(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded: list[str] = []

    def fake_load(_config: Any, label: str, *_args: Any) -> FakeAdapter:
        loaded.append(label)
        return FakeAdapter()

    monkeypatch.setattr(phase, "load_adapter", fake_load)
    monkeypatch.setattr(
        phase,
        "evaluate_candidate",
        lambda label, *_args: {"label": label, "rows": 64},
    )
    fake_manifest = manifest("cuda")
    mods = {
        "resource_guard": object(),
        "fit_probe": SimpleNamespace(
            _manifest=lambda *_args: fake_manifest,
            resource_row=lambda *_args: {"stage": "candidate"},
        )
    }
    fake_cuda = SimpleNamespace(
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda)
    resources = tmp_path / "resources.jsonl"
    results, control = phase.evaluate_all_candidates(
        {
            "seeded_untrained_checkpoint": {
                "path": "/remote/seed.pt",
                "bytes": 1,
                "sha256": "f" * 64,
            }
        },
        {
            "checkpoint_stats": {
                "seeded_untrained_checkpoint": {},
                "pure_kl_primary_monotone_checkpoint": {},
                "kl_cache_primary_monotone_checkpoint": {},
            }
        },
        object(),
        {},
        tmp_path,
        mods,
        fake_torch,
        resources,
        object(),
    )
    assert loaded == [
        "seeded_untrained",
        "pure_kl_primary_monotone",
        "kl_cache_primary_monotone",
    ]
    assert set(results) == set(phase.LABELS)
    assert control["mapping"] == "primary_monotone"
    assert (tmp_path / "seeded-untrained-before.json").is_file()
    assert (tmp_path / "seeded-untrained-after.json").is_file()


def test_validate_only_and_output_schemas_are_cache_specific() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    assert "olmo-granite-cache-supervision-evaluation-cpu-validation/v1" in source
    assert "olmo-granite-cache-supervision-evaluation-result/v1" in source
    assert "olmo-granite-cache-supervision-evaluation-checkpoint-identities/v1" in source
    assert "olmo-granite-cache-supervision-native-reference/v1" in source
    assert "qwen-granite" not in source
    assert "normalized_depth_checkpoint" not in source
