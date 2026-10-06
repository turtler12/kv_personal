from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def load(name: str = "matched_fresh_eval_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "evaluate_phase.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind(path: Path, module: ModuleType) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": module.sha256(path),
    }


def checkpoint_metadata(
    module: ModuleType, checkpoint: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-repeat-pass-training-checkpoint/v1",
        "label": "endpoint-02496",
        "step": 2496,
        "dimensions": module.DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": module.SEED,
        "objective": "pure_kl",
        "checkpoint": checkpoint,
        "adapter_manifest": {},
        "prior_updates": 1536,
        "added_updates": 960,
        "cumulative_updates": 2496,
        "optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        **module.FLAGS,
    }


def test_fixed_matched_fresh_dev_only_contract() -> None:
    module = load()
    assert (
        module.CONFIG_SCHEMA
        == "qwen-granite-matched-fresh-coverage-evaluation-config/v1"
    )
    assert (
        module.RESULT_SCHEMA
        == "qwen-granite-matched-fresh-coverage-evaluation-result/v1"
    )
    assert module.LABELS == (
        "repeat_pass_endpoint_02496",
        "fresh_coverage_endpoint_02496",
    )
    assert module.TIMEOUT == 1800 and module.INNER_TIMEOUT == 1680
    assert {
        "data",
        "data_acceptance",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "repeat_training_acceptance",
        "repeat_training_result",
        "repeat_training_physical_closure",
        "fresh_training_acceptance",
        "fresh_training_result",
        "fresh_training_physical_closure",
        "prospective_inputs",
        "repeat_pass_endpoint_02496_checkpoint",
        "fresh_coverage_endpoint_02496_checkpoint",
        "seeded_untrained_checkpoint",
    } <= module.TOP_KEYS
    assert not (
        {"train_fit_selection", "train_native_references", "data_readiness"}
        & module.TOP_KEYS
    )


def test_real_frozen_data_is_exact_new_dev64_then_train960() -> None:
    module = load("matched_fresh_real_data")
    data = json.loads((STUDY / "data-v1/cases-v1.json").read_bytes())
    acceptance = json.loads(
        (STUDY / "data-v1/data-independent-acceptance-v1.json").read_bytes()
    )
    assert data["schema"] == "qwen-granite-matched-fresh-coverage-cases/v1"
    assert acceptance["verdict"] == "ACCEPT_FROZEN_MATCHED_FRESH_COHORT"
    assert len(data["validation_cases"]) == 64
    assert len(data["training_cases"]) == 960
    assert len({row["article_sha256"] for row in data["validation_cases"]}) == 64
    assert set(data["validation_ids"]).isdisjoint(data["training_ids"])
    assert acceptance["cases"]["sha256"] == module.sha256(
        STUDY / "data-v1/cases-v1.json"
    )


def test_real_source_manifest_has_dev_first_and_exact_order() -> None:
    module = load("matched_fresh_real_manifest")
    data = json.loads((STUDY / "data-v1/cases-v1.json").read_bytes())
    manifest = json.loads(
        (
            STUDY
            / "capture-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
        ).read_bytes()
    )
    rows = manifest["records"]
    assert (
        manifest["schema"]
        == "qwen-granite-matched-fresh-coverage-source-combined-manifest/v1"
    )
    assert len(rows) == 1024
    assert [row["case_id"] for row in rows[:64]] == data["validation_ids"]
    assert [row["case_id"] for row in rows[64:]] == [
        row["case_id"] for row in data["training_order"]
    ]
    assert {row["study_split"] for row in rows[:64]} == {"candidate_validation"}
    assert {row["study_split"] for row in rows[64:]} == {"training"}
    assert manifest["case_ids_sha256"] == module.canonical(
        [row["case_id"] for row in rows]
    )


def test_checkpoint_metadata_requires_exact_2496_lineage(tmp_path: Path) -> None:
    module = load("matched_fresh_checkpoint")
    checkpoint_path = tmp_path / "adapter.pt"
    checkpoint_path.write_bytes(b"stat-only")
    checkpoint = bind(checkpoint_path, module)
    metadata = checkpoint_metadata(module, checkpoint)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config = {
        "repeat_pass_endpoint_02496_checkpoint": checkpoint,
        "repeat_pass_endpoint_02496_metadata": bind(metadata_path, module),
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "repeat_pass_endpoint_02496_checkpoint",
        "repeat_pass_endpoint_02496_metadata",
        "qwen-granite-repeat-pass-training-checkpoint/v1",
        "endpoint-02496",
    )
    assert observed["cumulative_updates"] == 2496
    metadata["prior_updates"] = 576
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config["repeat_pass_endpoint_02496_metadata"] = bind(metadata_path, module)
    module._RAW_SNAPSHOTS.clear()
    with pytest.raises(module.EvaluationPhaseError, match="lineage changed"):
        module.validate_checkpoint_metadata(
            config,
            "repeat_pass_endpoint_02496_checkpoint",
            "repeat_pass_endpoint_02496_metadata",
            "qwen-granite-repeat-pass-training-checkpoint/v1",
            "endpoint-02496",
        )


def test_fresh_checkpoint_uses_actual_training_label(tmp_path: Path) -> None:
    module = load("matched_fresh_actual_fresh_label")
    checkpoint_path = tmp_path / "fresh.pt"
    checkpoint_path.write_bytes(b"stat-only")
    checkpoint = bind(checkpoint_path, module)
    metadata = checkpoint_metadata(module, checkpoint)
    metadata["schema"] = "qwen-granite-matched-fresh-coverage-training-checkpoint/v1"
    metadata["label"] = "fresh_coverage_endpoint_02496"
    metadata_path = tmp_path / "fresh.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config = {
        "fresh_coverage_endpoint_02496_checkpoint": checkpoint,
        "fresh_coverage_endpoint_02496_metadata": bind(metadata_path, module),
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "fresh_coverage_endpoint_02496_checkpoint",
        "fresh_coverage_endpoint_02496_metadata",
        "qwen-granite-matched-fresh-coverage-training-checkpoint/v1",
        "fresh_coverage_endpoint_02496",
    )
    assert observed["label"] == "fresh_coverage_endpoint_02496"


def test_native_references_freeze_before_any_candidate_load() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    tree = ast.parse(source)
    execute = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    rendered = ast.unparse(execute)
    assert rendered.index("native_references(") < rendered.index("for label in LABELS")
    assert rendered.index("'native-references-frozen'") < rendered.index(
        "for label in LABELS"
    )
    assert rendered.index("load_adapter(config, 'seeded_untrained'") < rendered.index(
        "for label in LABELS"
    )


def test_execute_contract_has_exact_three_stat_only_checkpoints_and_128_rows() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    assert '"evaluation_rows": 128' in source
    assert '"training_performed": False' in source
    assert '"dev_evaluation_performed": True' in source
    assert "historical_native_references" not in source
    tree = ast.parse(source)
    execute = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    rendered = ast.unparse(execute)
    for key in (
        "repeat_pass_endpoint_02496_checkpoint",
        "fresh_coverage_endpoint_02496_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        assert key in rendered


def test_normalized_row_preserves_five_arms_and_native_parity() -> None:
    module = load("matched_fresh_normalized")
    proof = {
        "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
        "suffix_trace": [],
    }
    arms = {
        name: {"metrics": {"kl_native_to_arm": 0.1, "nll_delta": 0.01}, **proof}
        for name in (
            "mapped_correct_source",
            "physical_source_zero",
            "within_bucket_wrong_source",
            "seeded_untrained",
        )
    }
    arms["native_cached"] = {
        "metrics": {"kl_native_to_arm": 0.0, "nll_delta": 0.0},
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        **proof,
    }
    row = module.normalized_row(
        {"case_id": "case", "article_sha256": "a" * 64, "arms": arms},
        "approximately-256",
    )
    assert set(row["arms"]) == set(arms)
    assert row["parity"]["argmax_matches"] == 64
    assert row["bucket"] == "approximately-256"


def test_validate_config_rejects_train_scope_or_extra_binding(tmp_path: Path) -> None:
    module = load("matched_fresh_exact_top")
    config: dict[str, Any] = {key: None for key in module.TOP_KEYS}
    config["schema"] = module.CONFIG_SCHEMA
    config["train_native_references"] = {}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(module.EvaluationPhaseError, match="config contract"):
        module.validate_config(config, path, module.sha256(path))


def test_candidate_adapter_dispatch_is_exact() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    for label, schema in (
        (
            "repeat_pass_endpoint_02496",
            "qwen-granite-repeat-pass-training-checkpoint/v1",
        ),
        (
            "fresh_coverage_endpoint_02496",
            "qwen-granite-matched-fresh-coverage-training-checkpoint/v1",
        ),
    ):
        assert label in source
        assert schema in source
    assert "endpoint-00576" not in source
    assert "endpoint-01536" not in source


def test_resource_and_cleanup_contract_remains_gh200_strict() -> None:
    module = load("matched_fresh_resources")
    assert module.SOURCE_IDENTITY.startswith("Qwen/Qwen3-4B-Instruct-2507@")
    assert module.TARGET_IDENTITY.startswith("ibm-granite/granite-3.3-8b-instruct@")
    source = (HERE / "evaluate_phase.py").read_text()
    assert '"external_owner_baseline": []' in source
    assert '"strict_zero": cleanup["strict_zero"]' in source
    assert 'resource_row(config, torch, "target-model-loaded")' in source
    assert 'resource_row(config, torch, "completed")' in source
    assert '"evaluation_cases_verified": 64' in source
    assert '"source_files_statted": 64' in source
    assert '"checkpoint_files_statted": 3' in source
    assert '"tensor_values_loaded": 0' in source


def test_bound_metadata_uses_one_nofollow_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("matched_fresh_snapshot")
    path = tmp_path / "input.json"
    original = b'{"value":"AAAA"}'
    replacement = b'{"value":"BBBB"}'
    assert len(original) == len(replacement)
    path.write_bytes(original)
    record = bind(path, module)
    _, first = module.bound_bytes(record)
    swap = tmp_path / "swap.json"
    swap.write_bytes(replacement)
    swap.replace(path)
    _, second = module.bound_bytes(record)
    assert first == second == original
    link = tmp_path / "link.json"
    link.symlink_to(path)
    link_record = {**record, "path": str(link)}
    module._RAW_SNAPSHOTS.clear()
    with pytest.raises(OSError):
        module.bound_bytes(link_record)


def test_helper_executes_verified_snapshot_after_atomic_replacement(
    tmp_path: Path,
) -> None:
    module = load("matched_fresh_helper_snapshot")
    path = tmp_path / "helper.py"
    original = b"VALUE = 'old'\n"
    replacement = b"VALUE = 'new'\n"
    path.write_bytes(original)
    record = bind(path, module)
    verified_path, raw = module.bound_bytes(record)
    swap = tmp_path / "helper-swap.py"
    swap.write_bytes(replacement)
    swap.replace(path)
    helper = module.load_module("matched_fresh_verified_helper", verified_path, raw)
    assert helper.VALUE == "old"


def test_tensor_load_rejects_same_size_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("matched_fresh_tensor_snapshot")
    path = tmp_path / "tensor.pt"
    path.write_bytes(b"original")
    value = bind(path, module)
    identity = module.stat_identity(path)
    replacement = tmp_path / "replacement.pt"
    replacement.write_bytes(b"replaced")
    real_open = module.os.open
    replaced = False

    def swapping_open(target: object, flags: int, *args: object) -> int:
        nonlocal replaced
        if Path(str(target)) == path and not replaced:
            replacement.replace(path)
            replaced = True
        return real_open(target, flags, *args)

    monkeypatch.setattr(module.os, "open", swapping_open)
    fake_torch = SimpleNamespace(load=lambda *args, **kwargs: {})
    with pytest.raises(module.EvaluationPhaseError, match="stat identity"):
        module.torch_load_statted(value, identity, fake_torch)

    link = tmp_path / "tensor-link.pt"
    link.symlink_to(path)
    linked = {**value, "path": str(link)}
    with pytest.raises(module.EvaluationPhaseError):
        module.torch_load_statted(linked, identity, fake_torch)
