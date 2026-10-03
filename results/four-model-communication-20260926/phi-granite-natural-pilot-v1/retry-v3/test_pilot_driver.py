from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def driver() -> Any:
    return load("retry_v2_pilot_driver", HERE / "pilot_driver.py")


def test_lineage_binds_repaired_solver_and_acceptance(
    driver: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver, "_initialization_sha", lambda value: value["digest"])
    protocol = {
        "data": {"sha256": "d" * 64},
        "code": {"cuda_ridge": {"sha256": "c" * 64}},
        "repair_validation": {"sha256": "v" * 64},
        "repair_independent_acceptance": {"sha256": "a" * 64},
    }
    manifest = {
        "models": {"phi3": {"identity": "phi"}, "granite": {"identity": "granite"}}
    }
    assert driver._lineage(
        protocol, manifest, {"digest": "i" * 64}, {"digest": "s" * 64}
    ) == {
        "source_identity": "phi",
        "target_identity": "granite",
        "training_data_sha256": "d" * 64,
        "initialization_proof_sha256": "i" * 64,
        "seed": 2026100103,
        "ridge": 0.01,
        "maximum_tokens": 16384,
        "initializer_backend": driver.INITIALIZER_BACKEND,
        "solver_validation_sha256": "s" * 64,
        "repair_code_sha256": "c" * 64,
        "repair_validation_sha256": "v" * 64,
        "repair_independent_acceptance_sha256": "a" * 64,
    }


class FakeCuda:
    def reset_peak_memory_stats(self) -> None:
        pass

    def max_memory_allocated(self) -> int:
        return 100

    def max_memory_reserved(self) -> int:
        return 200


class FakeGuard:
    def __init__(self, own: int = 100) -> None:
        self.own = own

    def resources(self, protocol: Any, *, admission: bool) -> dict[str, Any]:
        del protocol, admission
        time.sleep(0.002)
        return {"own_bytes": self.own}

    def binding(self, path: Path) -> dict[str, Any]:
        import hashlib

        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def test_guarded_initializer_samples_and_records_exact_solver_evidence(
    driver: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    evidence = [{"layer": index, "stage": "solve"} for index in range(40)]
    validation = {"layer_count": 40, "all_backward_errors_at_most_1e-10": True}
    monkeypatch.setattr(
        driver,
        "_initialize",
        lambda *args: (
            [args[-1](row) for row in evidence]
            and (object(), {"proof": True}, validation)
        ),
    )
    monkeypatch.setattr(driver, "_validate_solver_replay", lambda *args: None)
    torch = SimpleNamespace(cuda=FakeCuda())
    protocol = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    _, proof, observed, journal = driver._guarded_initialize(
        [], [], {}, protocol, torch, FakeGuard(), tmp_path / "evidence.jsonl"
    )
    assert proof == {"proof": True}
    assert observed == validation
    assert journal["process_sample_count"] >= 2
    assert journal["solver_evidence"]["bytes"] > 0
    assert journal["solver_evidence_sha256"] == driver.sha(tmp_path / "evidence.jsonl")


def test_guarded_initializer_rejects_transient_process_peak(
    driver: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        driver,
        "_initialize",
        lambda *args: (
            object(),
            {},
            {"layer_count": 40, "all_backward_errors_at_most_1e-10": True},
        ),
    )
    monkeypatch.setattr(driver, "_validate_solver_replay", lambda *args: None)
    protocol = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    with pytest.raises(ValueError, match="memory or solver guard"):
        driver._guarded_initialize(
            [],
            [],
            {},
            protocol,
            SimpleNamespace(cuda=FakeCuda()),
            FakeGuard((43 << 30) + 1),
            tmp_path / "over.jsonl",
        )


def test_guarded_initializer_fsyncs_partial_evidence_before_failure(
    driver: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail(*args: Any) -> Any:
        args[-1]({"layer": 0, "stage": "exact_original_system"})
        raise RuntimeError("numerical gate")

    monkeypatch.setattr(driver, "_initialize", fail)
    path = tmp_path / "partial.jsonl"
    with pytest.raises(RuntimeError, match="numerical gate"):
        driver._guarded_initialize(
            [],
            [],
            {},
            {
                "memory_preflight": {
                    "process_ceiling_bytes": 43 << 30,
                    "allocator_limit_bytes": 44 << 30,
                }
            },
            SimpleNamespace(cuda=FakeCuda()),
            FakeGuard(),
            path,
        )
    assert path.read_text().splitlines() == [
        '{"layer": 0, "stage": "exact_original_system"}'
    ]


def test_runtime_replays_real_all_layer_numerical_evidence(driver: Any) -> None:
    root = HERE.parent / "repair-v3/retrieved-v1/run-v1"
    validation = __import__("json").loads(
        (root / "all-layer-validation.json").read_text()
    )
    evidence = [
        __import__("json").loads(line)
        for line in (root / "layer-evidence.jsonl").read_text().splitlines()
    ]
    driver._validate_solver_replay(validation, evidence)
    evidence[1]["backward_error"] = 0.5
    with pytest.raises(ValueError, match="layer 0 replay"):
        driver._validate_solver_replay(validation, evidence)


def test_bundle_is_blocked_until_all_layer_acceptance_exists() -> None:
    builder = load("retry_v2_builder", HERE / "build_bundle.py")
    acceptance = builder.REPAIR / "repair-independent-acceptance-v1.json"
    if acceptance.is_file():
        assert (
            builder.repair_prerequisites()["repair_independent_acceptance"]
            == acceptance
        )
    else:
        with pytest.raises(ValueError, match="blocked on repair acceptance"):
            builder.repair_prerequisites()


def test_validate_preserves_full_v1_science_and_adds_repair_closure(
    driver: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builder = load("retry_v2_builder_validate", HERE / "build_bundle.py")
    stage = tmp_path / "stage"
    stage.mkdir()
    for name in [
        *driver.CODE_FILES.values(),
        "compare_pilot.py",
        "roster-manifest-v1.json",
        "cases-v1.json",
        "INDEPENDENT-PILOT-DESIGN.md",
    ]:
        (stage / name).write_text(name)
    repair = tmp_path / "all-layer-validation.json"
    repair.write_text("{}")
    acceptance = tmp_path / "repair-independent-acceptance-v1.json"
    acceptance.write_text("{}")
    review = tmp_path / "REPAIR-PROPOSAL.md"
    review.write_text("review")
    failed = tmp_path / "protocol-h100-v1.json"
    failed.write_text("{}")
    memory_acceptance = tmp_path / "memory-lifetime-probe-outcome-acceptance-v1.json"
    memory_acceptance.write_text("{}")
    prerequisites = {
        "repair_validation": repair,
        "repair_independent_acceptance": acceptance,
        "repair_design_review": review,
        "failed_v1_protocol": failed,
        "memory_lifetime_probe_acceptance": memory_acceptance,
    }
    for path in prerequisites.values():
        (stage / path.name).write_bytes(path.read_bytes())
    value = builder.make_protocol(stage, prerequisites)
    value["code"]["cuda_ridge"]["sha256"] = driver.REPAIR_CODE_SHA256
    value["memory_lifetime_probe_acceptance"]["sha256"] = (
        driver.MEMORY_PROBE_ACCEPTANCE_SHA256
    )
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(__import__("json").dumps(value))
    valid_repair = {
        "schema": "phi-granite-cuda-fp64-ridge-validation/v1",
        "layer_count": 40,
        "all_backward_errors_at_most_1e-10": True,
        "all_regularized_training_objectives_no_worse_than_zero": True,
        "all_postcast_coefficients_and_reports_finite": True,
    }
    valid_acceptance = {
        "schema": "phi-granite-cuda-ridge-independent-acceptance/v1",
        "verdict": "PASS_ALL_40_LAYER_NUMERICAL_VALIDATION",
        "quality_certified": False,
        "promotion_allowed": False,
    }
    valid_memory_acceptance = {
        "schema": "phi-granite-memory-lifetime-probe-independent-outcome/v1",
        "verdict": "ACCEPT_LIFETIME_BARRIER_FOR_PRODUCTION_RETRY",
        "checks": {
            "updates_completed": 16,
            "first_15_all_five_field_max_absolute_delta": 0.0,
            "strict_zero_cleanup": True,
        },
        "scope": {
            "production_retry_may_insert_exact_lifetime_barrier": True,
            "quality_certified": False,
            "promotion_allowed": False,
        },
    }
    repair.write_text(__import__("json").dumps(valid_repair))
    acceptance.write_text(__import__("json").dumps(valid_acceptance))
    memory_acceptance.write_text(__import__("json").dumps(valid_memory_acceptance))
    lookup = {
        "all-layer-validation.json": repair,
        "repair-independent-acceptance-v1.json": acceptance,
        "memory-lifetime-probe-outcome-acceptance-v1.json": memory_acceptance,
        "cases-v1.json": HERE.parent / "cases-v1.json",
    }

    def fake_check(record: Any) -> Path:
        name = Path(record["path"]).name
        return lookup.get(name, HERE / name)

    monkeypatch.setattr(driver, "check", fake_check)
    import resource_guard

    monkeypatch.setattr(
        driver.importlib.metadata, "version", lambda key: resource_guard.VERSIONS[key]
    )
    observed, payload = driver.validate(protocol_path, driver.sha(protocol_path))
    assert observed["objective"] == {
        "ce": 1.0,
        "kl_native_to_mapped": 1.0,
        "normalized_prefix_cache_mse": 0.02,
    }
    assert len(payload["training_order"]) == 128
    assert observed["post_update_lifetime_barrier"] == {
        "sequence": driver.POST_UPDATE_LIFETIME_BARRIER,
        "every_updates": 1,
        "validated_updates": 16,
        "acceptance_sha256": driver.MEMORY_PROBE_ACCEPTANCE_SHA256,
    }
    value["source_alias"] = "qwen3"
    protocol_path.write_text(__import__("json").dumps(value))
    with pytest.raises(ValueError, match="contract changed"):
        driver.validate(protocol_path, driver.sha(protocol_path))


def test_unchanged_base_helper_remains_phi_to_granite() -> None:
    base = load("retry_v2_base_contract", HERE.parent / "base_driver.py")
    assert (base.SOURCE_ALIAS, base.TARGET_ALIAS) == ("phi3", "granite")
    assert (base.SOURCE_LAYERS, base.SOURCE_WIDTH) == (32, 6144)


class ScratchTensor:
    def to(self, device: str) -> "ScratchTensor":
        return self

    def detach(self) -> "ScratchTensor":
        return self


class ScratchAdapter:
    def to(self, device: str) -> "ScratchAdapter":
        return self


class ScratchOptimizer:
    def __init__(self) -> None:
        self.state = {1: {"step": 1, "exp_avg": 2, "exp_avg_sq": 3}}

    def zero_grad(self, *, set_to_none: bool) -> None:
        assert set_to_none


def scratch_runtime(monkeypatch: pytest.MonkeyPatch, driver: Any) -> Any:
    monkeypatch.setitem(
        sys.modules,
        "base_driver",
        SimpleNamespace(checked_render=lambda *args: {"geometry": {"target": 1}}),
    )
    monkeypatch.setitem(
        sys.modules,
        "mesh_rendering",
        SimpleNamespace(alignment_plan=lambda *args, **kwargs: {"device": "cuda:0"}),
    )
    monkeypatch.setitem(
        sys.modules,
        "train_core",
        SimpleNamespace(
            build_optimizer=lambda *args: ScratchOptimizer(),
            train_step=lambda *args: (
                time.sleep(0.03)
                or {
                    "loss": 1.0,
                    "optimizer_updates": 1,
                    "input_cache_gradient_norm": 2.0,
                    "pre_clip_grad_norm": 3.0,
                }
            ),
        ),
    )
    monkeypatch.setattr(driver, "check", lambda record: Path("capture.pt"))
    return SimpleNamespace(
        load=lambda *args, **kwargs: {"source": ScratchTensor(), "source_geometry": {}},
        cuda=SimpleNamespace(
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 10,
            max_memory_reserved=lambda: 20,
            memory_allocated=lambda: 5,
            memory_reserved=lambda: 8,
        ),
    )


def test_original_scratch_boundary_still_allocates_adam_and_discards_weights(
    driver: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = scratch_runtime(monkeypatch, driver)
    protocol = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    result = driver._scratch(
        object(),
        ScratchAdapter(),
        protocol,
        {"scratch_train_id": "x", "cases": [{"id": "x"}]},
        {"x": {"file": {}}},
        torch,
        SimpleNamespace(resources=lambda *args, **kwargs: {"own_bytes": 30 << 30}),
        lambda row: None,
    )
    assert result["optimizer_state_tensor_entries"] == 3
    assert result["weights_discarded"] is True


def test_original_scratch_boundary_rejects_transient_over_cap(
    driver: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = scratch_runtime(monkeypatch, driver)
    samples = iter([40 << 30, 44 << 30, 42 << 30])

    def resources(protocol: Any, admission: bool = False) -> dict[str, int]:
        del admission
        value = next(samples, 42 << 30)
        if value > protocol["memory_preflight"]["process_ceiling_bytes"]:
            raise ValueError("native process exceeded its memory ceiling")
        return {"own_bytes": value}

    protocol = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    with pytest.raises(ValueError, match="sampler failed closed"):
        driver._scratch(
            object(),
            ScratchAdapter(),
            protocol,
            {"scratch_train_id": "x", "cases": [{"id": "x"}]},
            {"x": {"file": {}}},
            torch,
            SimpleNamespace(resources=resources),
            lambda row: None,
        )
