from __future__ import annotations

import ast
import importlib.util
import json
import math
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
        "encoder": [40, 4096, 256],
        "film_scale_bias": [40, 1, 256],
        "film_scale_weight": [40, 8, 256],
        "film_shift_bias": [40, 1, 256],
        "film_shift_weight": [40, 8, 256],
        "residual_down": [40, 256, 64],
        "residual_up": [40, 64, 2048],
        "x_mean": [40, 1, 4096],
        "x_scale": [40, 1, 4096],
        "y_mean": [40, 1, 2048],
        "y_scale": [40, 1, 2048],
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
    direct = arm == module.TREATMENT
    value = {
        "schema": (
            "qwen-granite-direct-map-quality-training-checkpoint/v1"
            if direct
            else "qwen-granite-cache-supervision-paired-training-checkpoint/v1"
        ),
        "label": "direct_map_endpoint_03456" if direct else f"{arm}_endpoint_03456",
        "step": 3456,
        "dimensions": module.DIMENSIONS,
        "mapping": "direct_primary_monotone" if direct else "normalized_depth",
        "seed": module.SEED,
        "objective": "pure_kl" if direct else arm,
        "checkpoint": checkpoint,
        "adapter_manifest": {
            **manifest_core,
            "manifest_sha256": module.canonical(manifest_core),
        },
        "raw_tensor_bytes": 278_282_560,
        "serialized_bytes_maximum": 311_836_992,
        "prior_updates": 2496,
        "added_updates": 960,
        "cumulative_updates": 3456,
        "optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        **module.FLAGS,
    }
    if direct:
        value.update(
            mapping_sha256=module.DIRECT_MAP_SHA256,
            historical_control=None,
            initialization_proof={
                "schema": "qwen-granite-direct-map-initialization-proof/v1",
                "strict_common_state_loaded": True,
                "override_stage": "cpu-before-device-optimizer-forward",
                "changed_state_entries": ["selected"],
                "unchanged_state_entry_count": 13,
                "unchanged_parameter_count": 9,
                "unchanged_buffer_count": 4,
                "selected": {
                    "kind": "buffer",
                    "shape": [40],
                    "dtype": "torch.int64",
                    "device": "cpu",
                    "source0_anchor": True,
                    "before_sha256": "a" * 64,
                    "after_sha256": "b" * 64,
                    "canonical_map_sha256": module.DIRECT_MAP_SHA256,
                },
                "unchanged_state_manifest_sha256": "c" * 64,
            },
            rng_reset_proof={
                "schema": "qwen-granite-direct-map-rng-reset-proof/v1",
                "seed": module.SEED,
                "lifecycle_boundary": "before-runtime-and-adapter-construction",
                "cpu": {"before_sha256": "d" * 64, "after_sha256": "e" * 64},
                "visible_cuda_device_count": 1,
                "cuda": [
                    {"index": 0, "before_sha256": "f" * 64, "after_sha256": "0" * 64}
                ],
            },
        )
    return value


def test_fixed_direct_map_dev_only_contract() -> None:
    module = load()
    assert (
        module.CONFIG_SCHEMA == "qwen-granite-direct-map-quality-evaluation-config/v1"
    )
    assert (
        module.RESULT_SCHEMA == "qwen-granite-direct-map-quality-evaluation-result/v1"
    )
    assert module.LABELS == (
        "pure_kl_control_endpoint_03456",
        "direct_map_endpoint_03456",
    )
    assert module.TIMEOUT == 600 and module.INNER_TIMEOUT == 480
    assert {
        "data",
        "data_acceptance",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "historical_training_acceptance",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        "proposal",
        "proposal_review",
        "pure_kl_control_endpoint_03456_checkpoint",
        "direct_map_endpoint_03456_checkpoint",
        "seeded_untrained_checkpoint",
    } <= module.TOP_KEYS
    assert not (
        {"train_fit_selection", "train_native_references", "data_readiness"}
        & module.TOP_KEYS
    )


def test_real_frozen_data_is_exact_outcome_blind_dev64() -> None:
    module = load("cache_supervision_real_data")
    data_path = STUDY / "cohort-v1/data-v1/cases-v1.json"
    data = json.loads(data_path.read_bytes())
    acceptance = json.loads(
        (STUDY / "cohort-v1/cohort-independent-acceptance-v1.json").read_bytes()
    )
    assert data["schema"] == "qwen-granite-direct-map-quality-cases/v1"
    assert acceptance["verdict"] == "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT"
    assert len(data["validation_cases"]) == 64
    assert len({row["article_sha256"] for row in data["validation_cases"]}) == 64
    assert data["validation_order_sha256"] == module.canonical(data["validation_ids"])
    assert acceptance["data"]["sha256"] == module.sha256(data_path)


def test_actual_current_training_collection_uses_installed_protocol_and_file_binding(
    tmp_path: Path,
) -> None:
    module = load("direct_map_actual_training_closure")
    training = STUDY / "training-v1"
    acceptance_path = training / "training-independent-acceptance-v1.json"
    result_path = training / "collection-v1/metadata/run-v1/result.json"
    closure_path = training / "collection-v1/physical-closure.json"
    config = {
        "training_acceptance": bind(acceptance_path, module),
        "training_result": bind(result_path, module),
        "training_physical_closure": bind(closure_path, module),
    }

    result, closure = module.validate_current_training_acceptance(config)
    assert "config" not in closure and "result" not in closure
    assert closure["installed"]["protocol-gh200-v1.json"] == result["config_sha256"]
    assert module.same_content(
        closure["files"]["run-v1/result.json"], config["training_result"]
    )

    acceptance = json.loads(acceptance_path.read_bytes())
    closure = json.loads(closure_path.read_bytes())
    closure["installed"]["protocol-gh200-v1.json"] = "0" * 64
    hostile_closure = tmp_path / "physical-closure.json"
    hostile_closure.write_text(json.dumps(closure, sort_keys=True))
    acceptance["physical_closure"] = bind(hostile_closure, module)
    hostile_acceptance = tmp_path / "acceptance.json"
    hostile_acceptance.write_text(json.dumps(acceptance, sort_keys=True))
    config["training_acceptance"] = bind(hostile_acceptance, module)
    config["training_physical_closure"] = bind(hostile_closure, module)
    module._RAW_SNAPSHOTS.clear()
    with pytest.raises(module.EvaluationPhaseError, match="accepted physical closure"):
        module.validate_current_training_acceptance(config)

    closure = json.loads(closure_path.read_bytes())
    closure["files"]["run-v1/result.json"]["sha256"] = "1" * 64
    hostile_closure.write_text(json.dumps(closure, sort_keys=True))
    acceptance["physical_closure"] = bind(hostile_closure, module)
    hostile_acceptance.write_text(json.dumps(acceptance, sort_keys=True))
    config["training_acceptance"] = bind(hostile_acceptance, module)
    config["training_physical_closure"] = bind(hostile_closure, module)
    module._RAW_SNAPSHOTS.clear()
    with pytest.raises(module.EvaluationPhaseError, match="accepted physical closure"):
        module.validate_current_training_acceptance(config)


def test_checkpoint_metadata_requires_exact_3456_lineage(tmp_path: Path) -> None:
    module = load("cache_supervision_checkpoint")
    checkpoint_path = tmp_path / "adapter.pt"
    checkpoint_path.write_bytes(b"stat-only")
    checkpoint = bind(checkpoint_path, module)
    metadata = checkpoint_metadata(module, checkpoint, module.CONTROL)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config = {
        "pure_kl_control_endpoint_03456_checkpoint": checkpoint,
        "pure_kl_control_endpoint_03456_metadata": bind(metadata_path, module),
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "pure_kl_control_endpoint_03456_checkpoint",
        "pure_kl_control_endpoint_03456_metadata",
        module.CONTROL,
    )
    assert observed["cumulative_updates"] == 3456
    metadata["prior_updates"] = 576
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config["pure_kl_control_endpoint_03456_metadata"] = bind(metadata_path, module)
    module._RAW_SNAPSHOTS.clear()
    with pytest.raises(module.EvaluationPhaseError, match="lineage changed"):
        module.validate_checkpoint_metadata(
            config,
            "pure_kl_control_endpoint_03456_checkpoint",
            "pure_kl_control_endpoint_03456_metadata",
            module.CONTROL,
        )


def test_treatment_checkpoint_uses_same_base_inventory(
    tmp_path: Path,
) -> None:
    module = load("cache_supervision_treatment_label")
    checkpoint_path = tmp_path / "fresh.pt"
    checkpoint_path.write_bytes(b"stat-only")
    checkpoint = bind(checkpoint_path, module)
    control_path = tmp_path / "control.pt"
    control_path.write_bytes(b"historical-stat-only")
    control = bind(control_path, module)
    metadata = checkpoint_metadata(module, checkpoint, module.TREATMENT)
    metadata["historical_control"] = control
    metadata_path = tmp_path / "fresh.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config = {
        "pure_kl_control_endpoint_03456_checkpoint": control,
        "direct_map_endpoint_03456_checkpoint": checkpoint,
        "direct_map_endpoint_03456_metadata": bind(metadata_path, module),
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "direct_map_endpoint_03456_checkpoint",
        "direct_map_endpoint_03456_metadata",
        module.TREATMENT,
    )
    assert observed["label"] == "direct_map_endpoint_03456"
    assert observed["adapter_manifest"]["tensor_count"] == 13
    metadata["mapping"] = "normalized_depth"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config["direct_map_endpoint_03456_metadata"] = bind(metadata_path, module)
    module._RAW_SNAPSHOTS.clear()
    with pytest.raises(module.EvaluationPhaseError, match="lineage changed"):
        module.validate_checkpoint_metadata(
            config,
            "direct_map_endpoint_03456_checkpoint",
            "direct_map_endpoint_03456_metadata",
            module.TREATMENT,
        )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("mapping_sha256",), "0" * 64),
        (("initialization_proof", "changed_state_entries"), []),
        (("initialization_proof", "selected", "source0_anchor"), False),
        (("rng_reset_proof", "lifecycle_boundary"), "after-adapter-construction"),
        (("rng_reset_proof", "visible_cuda_device_count"), 0),
    ],
)
def test_direct_checkpoint_rejects_malformed_initialization_proofs(
    tmp_path: Path, path: tuple[str, ...], value: object
) -> None:
    module = load("direct_map_checkpoint_proof_hostile_" + "_".join(path))
    checkpoint_path = tmp_path / "direct.pt"
    checkpoint_path.write_bytes(b"stat-only")
    control_path = tmp_path / "control.pt"
    control_path.write_bytes(b"historical-stat-only")
    checkpoint = bind(checkpoint_path, module)
    control = bind(control_path, module)
    metadata = checkpoint_metadata(module, checkpoint, module.TREATMENT)
    metadata["historical_control"] = control
    target: dict[str, Any] = metadata
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    metadata_path = tmp_path / "direct.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True))
    config = {
        "pure_kl_control_endpoint_03456_checkpoint": control,
        "direct_map_endpoint_03456_checkpoint": checkpoint,
        "direct_map_endpoint_03456_metadata": bind(metadata_path, module),
    }
    with pytest.raises(module.EvaluationPhaseError, match="lineage changed"):
        module.validate_checkpoint_metadata(
            config,
            "direct_map_endpoint_03456_checkpoint",
            "direct_map_endpoint_03456_metadata",
            module.TREATMENT,
        )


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
    assert rendered.index("for label in LABELS") < rendered.index(
        "load_adapter(config, 'seeded_untrained'"
    )
    assert "seeded-controls-proof.json" in rendered
    assert rendered.index("seeded-controls-proof.json") < rendered.index(
        "model-after.json"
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
            "pure_kl_control_endpoint_03456",
            "qwen-granite-cache-supervision-paired-training-checkpoint/v1",
        ),
        (
            "direct_map_endpoint_03456",
            "qwen-granite-direct-map-quality-training-checkpoint/v1",
        ),
    ):
        assert label in source
        assert schema in source
    assert "CapacityPositionAwareAdapter" not in source
    assert 'base_class = mods["mesh_adapter"].PositionAwareAdapter' in source


def test_seeded_controls_share_float_state_and_differ_only_in_selected_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("direct_map_seeded_controls")
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        module,
        "DIMENSIONS",
        {
            "source_layers": 36,
            "source_width": 2,
            "target_layers": 40,
            "target_width": 2,
            "rank": 1,
            "residual_rank": 1,
        },
    )
    monkeypatch.setattr(module, "same_manifest_after_cpu_to_cuda", lambda *_args: True)

    class Adapter(torch.nn.Module):
        def __init__(self, **_kwargs: Any) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))
            self.register_buffer("selected", torch.tensor(module.NORMALIZED_MAP))

        def to(self, *_args: Any, **_kwargs: Any):
            return self

    class Selected:
        @staticmethod
        def mapped_adapter_class(base, _label, _torch):
            return base

    manifest = {"floating": "same"}
    mods = {
        "mesh_adapter": SimpleNamespace(PositionAwareAdapter=Adapter),
        "selected_layer_training": Selected,
        "fit_probe": SimpleNamespace(_manifest=lambda *_args: manifest),
    }
    payload = {
        "schema": "qwen-granite-adapter-fit-checkpoint/v1",
        "objective": "pure_kl",
        "label": "seeded-untrained",
        "step": 0,
        "dimensions": module.DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": module.SEED,
        "state_dict": Adapter().state_dict(),
    }
    checkpoint = tmp_path / "seeded.pt"
    torch.save(payload, checkpoint)
    checkpoint_binding = bind(checkpoint, module)
    metadata_path = tmp_path / "seeded.json"
    metadata_path.write_text(json.dumps({"adapter_manifest": manifest}))
    identity = module.stat_identity(checkpoint)
    anchors_path = tmp_path / "anchors.json"
    anchors_path.write_text(json.dumps({"files": [identity, identity, identity]}))
    config = {
        "pure_kl_control_endpoint_03456_checkpoint": checkpoint_binding,
        "direct_map_endpoint_03456_checkpoint": checkpoint_binding,
        "seeded_untrained_checkpoint": checkpoint_binding,
        "seeded_untrained_metadata": bind(metadata_path, module),
        "checkpoint_stat_identities": bind(anchors_path, module),
    }
    normalized = module.load_adapter(
        config,
        "seeded_untrained",
        mods,
        torch,
        object(),
        mapping_label=module.LABELS[0],
    )
    direct = module.load_adapter(
        config,
        "seeded_untrained",
        mods,
        torch,
        object(),
        mapping_label=module.LABELS[1],
    )
    assert normalized._evaluation_floating_digest == direct._evaluation_floating_digest
    assert normalized.selected.tolist() == module.NORMALIZED_MAP
    assert direct.selected.tolist() == module.DIRECT_MAP
    assert normalized.selected.tolist() != direct.selected.tolist()


def test_proposal_markdown_is_bound_as_bytes_not_json(tmp_path: Path) -> None:
    module = load("cache_supervision_proposal_markdown")
    proposal = tmp_path / "PROPOSAL.md"
    proposal.write_text("# Prospective cache-supervision proposal\n")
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
