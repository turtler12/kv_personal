from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def load(name: str = "matched_fresh_eval_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "evaluate_phase.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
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
    module: ModuleType, checkpoint: dict[str, Any], arm: str
) -> dict[str, Any]:
    specs = {
        "bias": [40, 1, 2048],
        "decoder": [40, 256, 2048],
        "encoder": [40, 16384, 256],
        "film_scale_bias": [40, 1, 256],
        "film_scale_weight": [40, 8, 256],
        "film_shift_bias": [40, 1, 256],
        "film_shift_weight": [40, 8, 256],
        "residual_down": [40, 256, 64],
        "residual_up": [40, 64, 2048],
        "x_mean": [40, 1, 16384],
        "x_scale": [40, 1, 16384],
        "y_mean": [40, 1, 2048],
        "y_scale": [40, 1, 2048],
    }
    if arm == module.TREATMENT:
        specs |= {
            "capacity_decoder": [40, 64, 2048],
            "capacity_encoder": [40, 16384, 64],
        }
    rows = []
    for name, shape in sorted(specs.items()):
        rows.append(
            {
                "name": name,
                "shape": shape,
                "count": math.prod(shape),
                "dtype": "torch.float32",
                "device": "cuda",
                "native_sha256": "a" * 64,
                "finite": True,
            }
        )
    manifest_core = {"tensor_count": len(rows), "finite": True, "tensors": rows}
    return {
        "schema": "olmo-granite-primary-capacity-paired-training-checkpoint/v1",
        "label": f"{arm}_endpoint_02048",
        "arm": arm,
        "step": 2048,
        "dimensions": module.DIMENSIONS,
        "mapping": "primary_monotone",
        "seed": module.SEED,
        "objective": "pure_kl",
        "checkpoint": checkpoint,
        "adapter_manifest": {
            **manifest_core,
            "manifest_sha256": module.canonical(manifest_core),
        },
        "raw_tensor_bytes": 1,
        "serialized_bytes_maximum": 2,
        **module.FLAGS,
    }


def test_fixed_primary_capacity_dev_only_contract() -> None:
    module = load()
    assert module.CONFIG_SCHEMA == "olmo-granite-primary-capacity-evaluation-config/v1"
    assert module.RESULT_SCHEMA == "olmo-granite-primary-capacity-evaluation-result/v1"
    assert module.LABELS == (
        "fixed_primary_control_endpoint_02048",
        "independent_rank64_treatment_endpoint_02048",
    )
    assert module.TIMEOUT == 1800 and module.INNER_TIMEOUT == 1680
    assert {
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        "proposal",
        "proposal_review",
        "fixed_primary_control_endpoint_02048_checkpoint",
        "independent_rank64_treatment_endpoint_02048_checkpoint",
        "seeded_untrained_checkpoint",
    } <= module.TOP_KEYS
    assert not (
        {"train_fit_selection", "train_native_references", "data_readiness"}
        & module.TOP_KEYS
    )


def test_real_frozen_data_is_exact_outcome_blind_dev64() -> None:
    module = load("primary_capacity_real_data")
    data_path = STUDY / "cohort-v1/data-v1/cases-v1.json"
    data = json.loads(data_path.read_bytes())
    acceptance = json.loads(
        (STUDY / "cohort-v1/cohort-independent-acceptance-v1.json").read_bytes()
    )
    assert data["schema"] == "olmo-granite-primary-capacity-cases/v1"
    assert acceptance["verdict"] == "ACCEPT_FROZEN_PRIMARY_CAPACITY_DEV64_COHORT"
    assert len(data["validation_cases"]) == 64
    assert len({row["article_sha256"] for row in data["validation_cases"]}) == 64
    assert data["validation_order_sha256"] == module.canonical(data["validation_ids"])
    assert acceptance["data"]["sha256"] == module.sha256(data_path)


def test_future_source_manifest_contract_matches_frozen_capture_producer() -> None:
    capture_source = (STUDY / "capture-v1/capture_phase.py").read_text()
    evaluation_source = (HERE / "evaluate_phase.py").read_text()
    schema = "olmo-granite-primary-capacity-source-combined-manifest/v1"
    assert schema in capture_source and schema in evaluation_source
    for field in ("total_cases", "training_cases", "dev_cases", "study_split"):
        assert field in capture_source and field in evaluation_source
    assert '"training_cases": TRAIN_CASES' in capture_source
    assert "TRAIN_CASES = 0" in capture_source


def test_checkpoint_metadata_requires_exact_2048_lineage(tmp_path: Path) -> None:
    module = load("primary_capacity_checkpoint")
    checkpoint_path = tmp_path / "adapter.pt"
    checkpoint_path.write_bytes(b"stat-only")
    checkpoint = bind(checkpoint_path, module)
    metadata = checkpoint_metadata(module, checkpoint, module.CONTROL)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config = {
        "fixed_primary_control_endpoint_02048_checkpoint": checkpoint,
        "fixed_primary_control_endpoint_02048_metadata": bind(metadata_path, module),
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "fixed_primary_control_endpoint_02048_checkpoint",
        "fixed_primary_control_endpoint_02048_metadata",
        module.CONTROL,
    )
    assert observed["step"] == 2048
    metadata["step"] = 576
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config["fixed_primary_control_endpoint_02048_metadata"] = bind(
        metadata_path, module
    )
    module._RAW_SNAPSHOTS.clear()
    with pytest.raises(module.EvaluationPhaseError, match="lineage changed"):
        module.validate_checkpoint_metadata(
            config,
            "fixed_primary_control_endpoint_02048_checkpoint",
            "fixed_primary_control_endpoint_02048_metadata",
            module.CONTROL,
        )


def test_treatment_checkpoint_has_finite_nonzero_capacity_inventory(
    tmp_path: Path,
) -> None:
    module = load("primary_capacity_treatment_label")
    checkpoint_path = tmp_path / "fresh.pt"
    checkpoint_path.write_bytes(b"stat-only")
    checkpoint = bind(checkpoint_path, module)
    metadata = checkpoint_metadata(module, checkpoint, module.TREATMENT)
    metadata_path = tmp_path / "fresh.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config = {
        "independent_rank64_treatment_endpoint_02048_checkpoint": checkpoint,
        "independent_rank64_treatment_endpoint_02048_metadata": bind(
            metadata_path, module
        ),
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "independent_rank64_treatment_endpoint_02048_checkpoint",
        "independent_rank64_treatment_endpoint_02048_metadata",
        module.TREATMENT,
    )
    assert observed["label"] == "independent_rank64_treatment_endpoint_02048"


@pytest.mark.parametrize(
    ("arm", "filename"),
    (
        (
            "fixed_primary_control",
            "adapter-endpoint-fixed_primary_control-02048.json",
        ),
        (
            "independent_rank64_treatment",
            "adapter-endpoint-independent_rank64_treatment-02048.json",
        ),
    ),
)
def test_actual_accepted_training_endpoint_metadata_matches_contract(
    arm: str, filename: str
) -> None:
    module = load(f"primary_capacity_actual_{arm}")
    path = (
        STUDY
        / "training-v1/retrieved-training-host-contract-v2/run-v1"
        / arm
        / filename
    )
    metadata = json.loads(path.read_bytes())
    label = f"{arm}_endpoint_02048"
    config = {
        f"{label}_checkpoint": metadata["checkpoint"],
        f"{label}_metadata": bind(path, module),
    }
    observed = module.validate_checkpoint_metadata(
        config,
        f"{label}_checkpoint",
        f"{label}_metadata",
        arm,
    )
    assert observed == metadata


def test_actual_seeded_control_metadata_matches_h_route_contract() -> None:
    metadata = json.loads(
        (
            STUDY.parent
            / "olmo-granite-selected-layer-comparison-v1"
            / "initialization-trace-retry-v1/retrieved-initialization-v1/run-v1"
            / "initialization/adapter-seeded-untrained.json"
        ).read_bytes()
    )
    assert metadata["schema"] == (
        "olmo-granite-selected-layer-initialization-checkpoint/v1"
    )
    assert metadata["dimensions"] == load().DIMENSIONS
    assert metadata["mapping"] == "primary_monotone"
    assert len(metadata["mapping_values"]) == 40
    assert metadata["adapter_manifest"]["tensor_count"] == 13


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
    assert "f'{LABELS[0]}_checkpoint'" in rendered
    assert "f'{LABELS[1]}_checkpoint'" in rendered
    assert "seeded_untrained_checkpoint" in rendered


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
            "fixed_primary_control_endpoint_02048",
            "olmo-granite-primary-capacity-paired-training-checkpoint/v1",
        ),
        (
            "independent_rank64_treatment_endpoint_02048",
            "olmo-granite-primary-capacity-paired-training-checkpoint/v1",
        ),
    ):
        assert label in source
        assert schema in source
    assert "PrimaryCapacityPositionAwareAdapter" in source
    assert "map_primary_capacity_content" in source
    assert "capacity branch is not finite and active" in source


def test_actual_capacity_branch_must_be_finite_and_nonzero() -> None:
    module = load("primary_capacity_branch_validation")
    capacity = load_module(
        "primary_capacity_actual_adapter",
        STUDY / "adapter-v1/primary_capacity_adapter.py",
    )
    adapter_tests = load_module(
        "primary_capacity_adapter_test_helpers_for_validation",
        STUDY / "adapter-v1/test_primary_capacity_adapter.py",
    )
    adapter = capacity.upgrade_primary_capacity_adapter(adapter_tests.base_adapter())
    with pytest.raises(module.EvaluationPhaseError, match="finite and active"):
        module.validate_capacity_branch(adapter, torch)
    with torch.no_grad():
        adapter.capacity_decoder.fill_(0.25)
    module.validate_capacity_branch(adapter, torch)
    with torch.no_grad():
        adapter.capacity_encoder.zero_()
    with pytest.raises(module.EvaluationPhaseError, match="finite and active"):
        module.validate_capacity_branch(adapter, torch)


def test_actual_capacity_branch_contribution_is_scaled_finite_and_nonzero() -> None:
    module = load("primary_capacity_branch_contribution")
    adapter_tests = load_module(
        "latent_primary_capacity_adapter_test_helpers",
        STUDY / "adapter-v1/test_primary_capacity_adapter.py",
    )
    capacity = load_module(
        "primary_capacity_contribution_adapter",
        STUDY / "adapter-v1/primary_capacity_adapter.py",
    )
    adapter = capacity.upgrade_primary_capacity_adapter(adapter_tests.base_adapter())
    with torch.no_grad():
        adapter.capacity_decoder.fill_(0.02)
    source = adapter_tests.source()
    plan = adapter_tests.alignment()
    observed = module.capacity_branch_contribution(adapter, source, plan, torch)
    _, capacity_source = adapter.encode_paths(source)
    aligned = adapter.align_capacity(capacity_source, plan)
    expected = torch.bmm(aligned, adapter.capacity_decoder) * adapter.y_scale
    assert observed == {
        "norm": float(torch.linalg.vector_norm(expected.float()).item()),
        "units": "scaled_target_cache_l2",
        "finite": True,
        "nonzero": True,
    }
    with torch.no_grad():
        adapter.capacity_decoder.zero_()
    with pytest.raises(module.EvaluationPhaseError, match="contribution"):
        module.capacity_branch_contribution(adapter, source, plan, torch)


def test_proposal_markdown_is_bound_as_bytes_not_json(tmp_path: Path) -> None:
    module = load("primary_capacity_proposal_markdown")
    proposal = tmp_path / "PROPOSAL.md"
    proposal.write_text("# Prospective primary-capacity proposal\n")
    record = bind(proposal, module)
    _, raw = module.bound_bytes(record)
    assert raw == proposal.read_bytes()
    source = (HERE / "evaluate_phase.py").read_text()
    prerequisites = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_prerequisites"
    )
    rendered = ast.unparse(prerequisites)
    assert "bound_bytes(config['proposal'])" in rendered
    assert "read_bound(config, 'proposal')" not in rendered


def test_treatment_persists_per_case_branch_contributions() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    assert 'f"{label}-branch-contributions.jsonl"' in source
    assert 'result["branch_contributions"] = binding(contribution_path)' in source
    assert '"cases": 64' in source
    assert '"units": "scaled_target_cache_l2"' in source


def test_resource_and_cleanup_contract_remains_h100_strict() -> None:
    module = load("matched_fresh_resources")
    assert module.SOURCE_IDENTITY.startswith("allenai/OLMo-2-1124-7B-Instruct@")
    assert module.DIMENSIONS["source_width"] == 8192
    assert (
        '"allocator_limit_bytes": 42 << 30' in (HERE / "evaluate_phase.py").read_text()
    )
    assert module.TARGET_IDENTITY.startswith("ibm-granite/granite-3.3-8b-instruct@")
    source = (HERE / "evaluate_phase.py").read_text()
    assert '"protected_pid": 68068' in source
    assert '"strict_zero": cleanup["strict_zero"]' in source
    assert 'resource_row(config, torch, "target-model-loaded")' in source
    assert 'resource_row(config, torch, "completed")' in source
    assert '"evaluation_cases_verified": 64' in source
    assert '"source_files_statted": 64' in source
    assert '"checkpoint_files_statted": 3' in source
    assert '"tensor_values_loaded": 0' in source
    assert "GH200" not in source
    snapshot = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "resource_snapshot"
    )
    rendered = ast.unparse(snapshot)
    assert "{protected} if admission else {protected, os.getpid()}" in rendered


def test_cuda_initialization_is_inside_failure_cleanup_boundary() -> None:
    tree = ast.parse((HERE / "evaluate_phase.py").read_text())
    execute = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    guarded = next(node for node in execute.body if isinstance(node, ast.Try))
    guarded_source = ast.unparse(guarded)
    assert "torch.cuda.set_device(0)" in guarded_source
    assert "torch.cuda.set_per_process_memory_fraction" in guarded_source
    assert "cleanup-error-state.json" in guarded_source
    assert "torch.cuda.empty_cache()" in guarded_source
    assert "not cleanup_complete" in guarded_source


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
