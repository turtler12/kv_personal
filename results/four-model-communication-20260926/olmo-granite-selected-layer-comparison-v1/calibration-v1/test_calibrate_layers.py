"""Focused CPU tests for the TRAIN-only calibration producer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
SPEC = importlib.util.spec_from_file_location("calibrate_layers", HERE / "calibrate_layers.py")
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


METRICS = load_module(
    "accepted_layer_metrics",
    RESULTS / "layer-correspondence-audit-v2/layer_metrics.py",
)
BUILDER = load_module("calibration_builder", HERE / "build_bundle.py")


class GuardedSamples(dict[str, tuple[Any, Any]]):
    frozen = False
    outer_ids: set[str]

    def __getitem__(self, key: str) -> tuple[Any, Any]:
        if key in self.outer_ids and not self.frozen:
            raise AssertionError("outer diagnostic opened before mapping freeze")
        return super().__getitem__(key)


def test_exact_algorithm_and_resource_contract() -> None:
    assert subject.ALGORITHM == {
        "fit_documents": 32, "selection_documents": 32, "outer_documents": 64,
        "samples_per_document": 8, "regular_positions": 128,
        "position_indices": [7, 23, 39, 55, 71, 87, 103, 119],
        "ridge_fraction": 0.01, "mapping": "monotone_maximum_sum",
        "forced_endpoints": False, "tie_break": "lowest_source_index",
        "selection_normalization": "fit32_only",
        "outer_refit_normalization": "fit_plus_selection64_only",
    }
    assert subject.CUDA["protected_pid"] == 68068
    assert subject.CUDA["minimum_free_bytes"] == 50 << 30
    assert subject.CUDA["allocator_limit_bytes"] == 44 << 30
    assert subject.CUDA["process_ceiling_bytes"] == 43 << 30
    assert subject.LOCK["device"] == 64769 and subject.LOCK["inode"] == 30718008


def test_resource_snapshot_requires_protected_and_active_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subject.os, "getpid", lambda: 1234)
    base = {"gpu": {"free_bytes": 60 << 30},
            "host_memory": {"available_bytes": 70 << 30, "process_rss_bytes": 1 << 30},
            "processes": [{"pid": 68068, "used_bytes": 1}], "own_bytes": 0,
            "free_disk_bytes": 40 << 30}
    guard = type("Guard", (), {"resources": staticmethod(lambda *_args, **_kwargs: base)})
    assert subject.resource_snapshot({"cuda": subject.CUDA}, guard, admission=True) == base
    with pytest.raises(subject.CalibrationError, match="ownership"):
        subject.resource_snapshot({"cuda": subject.CUDA}, guard, admission=False)
    active = {**base, "processes": [*base["processes"], {"pid": 1234, "used_bytes": 2}],
              "own_bytes": 2}
    active_guard = type("Guard", (), {"resources": staticmethod(lambda *_args, **_kwargs: active)})
    assert subject.resource_snapshot({"cuda": subject.CUDA}, active_guard, admission=False) == active


def test_fit32_freezes_before_outer_and_refits_combined64() -> None:
    generator = torch.Generator().manual_seed(subject.SEED)
    records: list[dict[str, Any]] = []
    samples: GuardedSamples = GuardedSamples()
    samples.outer_ids = set()
    for index in range(128):
        split = "fit" if index < 32 else "selection" if index < 64 else "outer_diagnostic"
        case_id = f"case-{index:03d}"
        records.append({"case_id": case_id, "calibration_split": split,
                        "source_stat_identity": {"path": case_id}})
        if split == "outer_diagnostic":
            samples.outer_ids.add(case_id)
        source = torch.randn(32, 8, 4, generator=generator, dtype=torch.float64)
        # Every target has a deterministic monotone best source, with V distinct from K.
        mapping = subject.normalized_depth_mapping()
        target = torch.stack([
            torch.cat((source[mapping[target], :, :3], source[mapping[target], :, 1:4]), dim=1)
            for target in range(40)
        ])
        samples[case_id] = (source, target)
    frozen_rows: list[dict[str, Any]] = []

    def freeze(value: dict[str, Any]) -> None:
        assert value["outer_cases_opened"] is False
        frozen_rows.append(value)
        samples.frozen = True

    result = subject.calibrate(samples, records, METRICS, torch, freeze)
    assert len(frozen_rows) == 1
    assert frozen_rows[0]["mapping"]["train_documents"] == 32
    assert result["mapping"]["strategy"] == "monotone_maximum_sum"
    assert result["outer_probe"]["fit_samples"] == 64 * 8
    assert result["outer_probe"]["eval_samples"] == 64 * 8
    assert set(result["comparisons"]) == {"primary_monotone", "normalized_depth"}


def test_mapping_tie_break_is_lowest_monotone_source() -> None:
    scores = torch.zeros(1, 32, 40, dtype=torch.float64)
    frozen = METRICS.freeze_mapping(scores, torch, monotone=True)
    assert frozen.source_by_target == (0,) * 40
    assert subject.normalized_depth_mapping()[0] == 0
    assert subject.normalized_depth_mapping()[-1] == 31


@pytest.mark.parametrize("provenance", ["new_source_capture", "accepted_fit_reuse"])
def test_capture_case_uses_sparse_source_alignment_but_not_target_alignment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provenance: str
) -> None:
    source_path = tmp_path / "source.pt"
    source_path.write_bytes(b"not-read")
    observed = source_path.stat()
    stat_identity = {"path": str(source_path), "bytes": observed.st_size,
                     "device": observed.st_dev, "inode": observed.st_ino,
                     "mtime_ns": observed.st_mtime_ns}
    source = torch.arange(32 * 10 * 8192, dtype=torch.float32).reshape(32, 10, 8192)
    geometry = {"token_count": 10, "regions": []}
    monkeypatch.setattr(subject, "stat_check", lambda _value: source_path)
    source_trace = [{"purpose": "source-prefix-capture"}]
    source_proof = {"input_tokens": 10}
    payload = {
        "case_id": "c",
        "article_sha256": "b" * 64, "source_geometry": geometry, "source": source,
        "prefix_ids": list(range(10)), "source_only_trace": source_trace,
        "prefill_proof": source_proof}
    if provenance == "new_source_capture":
        payload["schema"] = "olmo-granite-route-source-capture/v1"
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: payload)

    class Plan:
        target_index = torch.arange(128, dtype=torch.long)
        source_index = torch.full((128,), 3, dtype=torch.long)
        weight = torch.ones(128, dtype=torch.float32)
        edge_geometry = torch.zeros(128, 8, dtype=torch.float32)

    target = torch.randn(40, 128, 2048)
    prefix_ids = list(range(128))
    rendered = {"prefix_ids": prefix_ids, "prefix_tokens": 128,
                "geometry": {"regions": []}, "prefix_sha256": "a" * 64,
                "split_character": 17}
    runtime = type("Runtime", (), {"tokenizer": object(), "model": object(), "trace": []})()
    def prefix_cache(active: Any, rendered_value: Any, purpose: str) -> object:
        active.trace.append({"model_id": "granite", "purpose": purpose,
                             "input_tokens": 128,
                             "input_ids_sha256": subject.canonical([rendered_value["prefix_ids"]]),
                             "generated_native_prefix": True})
        return object()
    helpers = {
        "mesh_rendering": type("Rendering", (), {
            "render_natural": staticmethod(lambda *_args: rendered),
            "alignment_plan": staticmethod(lambda *_args: Plan()),
        }),
        "transfer_runtime": type("Transfer", (), {
            "prefix_cache": staticmethod(prefix_cache),
        }),
        "mesh_architectures": type("Architecture", (), {
            "cache_to_content": staticmethod(lambda *_args: target),
        }),
        "prepare_audit": type("Prepare", (), {
            "_positions": staticmethod(lambda *_args: list(range(128))),
        }),
    }
    raw_case = {"render_checks": {"granite": {
        "prefix_ids": {"count": 128, "sha256": subject.canonical(prefix_ids)},
        "prefix_tokens": 128, "prefix_sha256": "a" * 64, "split_character": 17}}}
    row = {"case_id": "c", "article_sha256": "b" * 64,
           "source_prefix_ids_sha256": subject.canonical(list(range(10))),
           "target_prefix_ids_sha256": subject.canonical(prefix_ids),
           "source_stat_identity": stat_identity}
    record = {"source_geometry": geometry, "source_only_trace": source_trace,
              "provenance": provenance,
              "prefill_proof": source_proof}
    aligned, chosen, evidence = subject.capture_case(
        runtime, raw_case, row, record, helpers, torch)
    assert aligned.shape == (32, 8, 8192)
    assert torch.equal(aligned[:, 0], source[:, 3])
    expected_positions = subject.POSITION_INDICES
    assert evidence["positions"] == expected_positions
    assert evidence["target_prefix_ids_sha256"] == subject.canonical(prefix_ids)
    assert evidence["target_batch_ids_sha256"] == subject.canonical([prefix_ids])
    assert torch.equal(chosen, target[:, expected_positions])


def test_actual_sparse_alignment_matches_dense_reference_without_production_dense_call() -> None:
    data = json.loads((STUDY / "calibration-data-v1.json").read_text())
    first = data["records"][0]
    cases = json.loads(
        (RESULTS / "olmo-granite-route-v1/data-v1/cases-v1.json").read_text()
    )
    source_manifest = json.loads(
        (RESULTS / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json").read_text()
    )
    assert any(row["id"] == first["case_id"] for row in cases["training_cases"])
    source_record = next(row for row in source_manifest["records"] if row["case_id"] == first["case_id"])
    rendering = load_module(
        "actual_mesh_rendering",
        RESULTS / "layer-correspondence-audit-v1/upload-v1/mesh_rendering.py",
    )
    # The accepted source geometry exercises the real sparse helper boundary;
    # target Granite geometry is rendered online and is intentionally not frozen.
    target_geometry = source_record["source_geometry"]
    plan = rendering.alignment_plan(source_record["source_geometry"], target_geometry)
    regular = load_module(
        "actual_prepare_audit",
        RESULTS / "layer-correspondence-audit-v1/prepare_audit.py",
    )._positions(target_geometry, 128)
    positions = [regular[index] for index in subject.POSITION_INDICES]
    generator = torch.Generator().manual_seed(5)
    source = torch.randn(32, plan.source_tokens, 4, generator=generator)
    sparse, digest = subject.apply_sparse_positions(plan, source, positions, torch)
    dense = torch.matmul(plan.to_dense()[positions].unsqueeze(0), source)
    assert torch.allclose(sparse, dense, atol=1e-6, rtol=1e-6)
    assert len(digest) == 64


def test_validate_config_rejects_changed_algorithm_before_source_stats(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    value: dict[str, Any] = {key: None for key in subject.TOP_KEYS}
    value.update({"schema": subject.CONFIG_SCHEMA, "worker_id": "h100",
                  "seed": subject.SEED, "timeout_seconds": subject.TIMEOUT,
                  "inner_timeout_seconds": subject.INNER_TIMEOUT,
                  "algorithm": {**subject.ALGORITHM, "fit_documents": 31},
                  "tensor_budget": subject.TENSOR_BUDGET, "cuda": subject.CUDA,
                  "lock": subject.LOCK, "flags": subject.FLAGS,
                  "helpers": {}, "code": {}})
    path.write_text(json.dumps(value))
    with pytest.raises(subject.CalibrationError, match="fixed calibration contract"):
        subject.validate_config(value, path, subject.sha256(path))


def test_builder_protocol_validates_against_actual_local_metadata_without_tensor_reads(
    tmp_path: Path,
) -> None:
    prospective = json.loads((STUDY / "prospective-inputs-v1.json").read_text())
    evidence = prospective["local_evidence_bindings"]
    accepted = {
        key: (STUDY / evidence[key]["path"]).resolve()
        for key in (
            "original_training_protocol", "original_training_physical_closure",
            "original_training_acceptance", "original_training_result",
            "position_selector_code",
        )
    }
    train = json.loads(accepted["original_training_protocol"].read_text())
    config, _files = BUILDER.protocol({"train": train, "accepted": accepted})
    local_by_sha: dict[str, Path] = {}
    for path in [
        STUDY / "calibration-data-v1.json", STUDY / "PLAN.md",
        STUDY / "prospective-inputs-v1.json", STUDY / "prospective-plan-review-v1.json",
        STUDY / "prepare_calibration.py", HERE / "calibrate_layers.py",
        HERE / "launch_calibration.py", HERE / "collect_calibration.py",
        RESULTS / "layer-correspondence-audit-v2/layer_metrics.py",
        accepted["position_selector_code"], accepted["original_training_physical_closure"],
        RESULTS / "olmo-granite-route-v1/data-v1/cases-v1.json",
        RESULTS / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json",
        RESULTS / "olmo-granite-coverage-extension-v1/training-v1/upload-v1/accepted-target-model-manifest.json",
    ]:
        assert path.is_file(), path
        local_by_sha[subject.sha256(path)] = path
    for name, record in train["helpers"].items():
        candidates = [path for path in RESULTS.rglob(f"{name}.py")
                      if subject.sha256(path) == record["sha256"]]
        assert candidates, name
        local_by_sha[record["sha256"]] = candidates[0]
    manifest_candidates = [path for path in RESULTS.rglob("roster-manifest-v1.json")
                           if subject.sha256(path) == train["manifest"]["sha256"]]
    assert manifest_candidates
    local_by_sha[train["manifest"]["sha256"]] = manifest_candidates[0]

    def localize(value: Any) -> Any:
        if isinstance(value, dict) and set(value) == {"path", "bytes", "sha256"}:
            return {**value, "path": str(local_by_sha[value["sha256"]])}
        if isinstance(value, dict):
            return {key: localize(item) for key, item in value.items()}
        return value

    local = localize(config)
    config_path = tmp_path / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(local, indent=2, sort_keys=True) + "\n")
    validated = subject.validate_config(
        local, config_path, subject.sha256(config_path), verify_source_stats=False)
    assert len(validated["data"]["records"]) == 128
    assert validated["target_spec"]["path"] == local["target_snapshot"]


def test_no_tensor_persistence_or_outcome_api_in_driver() -> None:
    text = (HERE / "calibrate_layers.py").read_text()
    assert "torch.save" not in text
    assert ".to_dense()" not in (HERE / "calibrate_layers.py").read_text()
    assert "continuation_logits" not in text
    assert "native-reference" not in text
    assert "tensor_files_created\": 0" in text
