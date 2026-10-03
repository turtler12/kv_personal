from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any, Any]:
    guard = load("resource_guard", HERE / "resource_guard.py")
    prepare = load("prepare_data", HERE / "prepare_data.py")
    fresh = load("fresh_adapter_init", HERE / "fresh_adapter_init.py")
    driver = load("phi_granite_driver", HERE / "pilot_driver.py")
    monkeypatch.setattr(
        driver.importlib.metadata, "version", lambda key: guard.VERSIONS[key]
    )
    return driver, guard, prepare, fresh


def binding(driver: Any, path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": driver.sha(path),
    }


def protocol(driver: Any, guard: Any, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    data = HERE / "cases-v1.json"
    plan = HERE / "INDEPENDENT-PILOT-DESIGN.md"
    manifest = HERE / "roster-manifest-v1.json"
    value: dict[str, Any] = {
        "schema": driver.SCHEMA,
        "worker_id": "h100",
        "source_alias": "phi3",
        "target_alias": "granite",
        "seed": 2026100103,
        "train_cases": 128,
        "validation_cases": 32,
        "case_count": 160,
        "updates": 128,
        "scored_tokens": 64,
        "timeout_seconds": 3600,
        "stage_timeout_seconds": {
            "source": 900,
            "initialization_scratch": 1200,
            "recipient": 1200,
        },
        "checkpoint_load_dtype": "float16",
        "source_execution_dtype": "float16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
        "objective": {
            "ce": 1.0,
            "kl_native_to_mapped": 1.0,
            "normalized_prefix_cache_mse": 0.02,
        },
        "dimensions": copy.deepcopy(driver.DIMENSIONS),
        "initialization": {
            "cases": 16,
            "seed": 2026100103,
            "ridge": 0.01,
            "maximum_tokens": 16384,
        },
        "memory_preflight": {
            "scratch_updates": 1,
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
            "rebuild_after": True,
        },
        "checkpoint_steps": [0, 128],
        "sole_evaluation_step": 128,
        "comparison_baselines": ["initializer"],
        "arms": copy.deepcopy(driver.ARMS),
        "parity": {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5},
        "validation_gates_per_bucket": {
            "minimum_mean_nll_gap_improvement": 0.1,
            "minimum_mean_teacher_kl_improvement": 0.1,
            "minimum_joint_improved_cases": 10,
            "source_control_mean_nll_and_kl_strict_advantage": True,
            "minimum_cases_beating_all_controls": 10,
        },
        "absolute_diagnostic_gates_per_bucket": {
            "maximum_nll_gap": 0.02,
            "maximum_teacher_kl": 0.02,
        },
        "training_authorized": True,
        "quality_certified": False,
        "promotion_allowed": False,
        "code": {
            key: binding(driver, HERE / name) for key, name in driver.CODE_FILES.items()
        },
        "manifest": binding(driver, manifest),
        "data": binding(driver, data),
        "plan": binding(driver, plan),
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068,
            **guard.LIMITS,
        },
        "runtime_versions": guard.VERSIONS,
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 1,
            "inode": 2,
        },
        "output_root": "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v1/h100",
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(value, sort_keys=True))
    return path, value


def test_validate_accepts_exact_protocol_and_real_payload(
    modules: Any, tmp_path: Path
) -> None:
    driver, guard, _, _ = modules
    path, value = protocol(driver, guard, tmp_path)
    observed, payload = driver.validate(path, driver.sha(path))
    assert observed == value
    assert len(payload["cases"]) == 160
    assert len(payload["initialization_ids"]) == 16
    assert all(
        set(row) == {"step", "block", "case_id"} and row["block"] == 1
        for row in payload["training_order"]
    )


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("source_alias", "qwen3"),
        ("target_alias", "phi3"),
        ("comparison_baselines", ["parent"]),
        ("checkpoint_steps", [0, 64, 128]),
        ("memory_preflight", {"scratch_updates": 0}),
    ],
)
def test_validate_rejects_protocol_mutations(
    modules: Any, tmp_path: Path, key: str, bad: Any
) -> None:
    driver, guard, _, _ = modules
    _, value = protocol(driver, guard, tmp_path)
    value[key] = bad
    path = tmp_path / f"bad-{key}.json"
    path.write_text(json.dumps(value, sort_keys=True))
    with pytest.raises(ValueError, match="contract changed"):
        driver.validate(path, driver.sha(path))


def test_lineage_is_fresh_phi_granite_and_hash_bound(modules: Any) -> None:
    driver, _, _, fresh = modules
    report = {"schema": "init", "case_ids": ["a"], "quality_certified": False}
    p = {"data": {"sha256": "d" * 64}}
    manifest = {
        "models": {
            "phi3": {"identity": "phi-frozen"},
            "granite": {"identity": "granite-frozen"},
        }
    }
    lineage = driver._lineage(p, manifest, report)
    assert lineage == {
        "source_identity": "phi-frozen",
        "target_identity": "granite-frozen",
        "training_data_sha256": "d" * 64,
        "initialization_proof_sha256": fresh._canonical(report),
        "seed": 2026100103,
        "ridge": 0.01,
        "maximum_tokens": 16384,
    }
    assert "parent_checkpoint_sha256" not in lineage


class FakeTensor:
    def __init__(self) -> None:
        self.device = "cpu"

    def to(self, device: str) -> "FakeTensor":
        self.device = device
        return self

    def detach(self) -> "FakeTensor":
        return self


class FakeAdapter:
    def to(self, device: str) -> "FakeAdapter":
        self.device = device
        return self


class FakeOptimizer:
    def __init__(self) -> None:
        self.state = {1: {"step": 1, "exp_avg": 2, "exp_avg_sq": 3}}

    def zero_grad(self, *, set_to_none: bool) -> None:
        assert set_to_none


def scratch_modules(monkeypatch: pytest.MonkeyPatch, driver: Any) -> tuple[Any, Any]:
    source = FakeTensor()
    fake_base = SimpleNamespace(
        checked_render=lambda runtime, case, rendering: {"geometry": {"target": 1}}
    )
    fake_render = SimpleNamespace(
        alignment_plan=lambda source_geometry, target_geometry, device: {
            "device": device
        }
    )
    optimizer = FakeOptimizer()
    fake_train = SimpleNamespace(
        build_optimizer=lambda adapter, torch: optimizer,
        train_step=lambda *args: (
            time.sleep(0.03)
            or {
                "loss": 1.0,
                "optimizer_updates": 1,
                "input_cache_gradient_norm": 2.0,
                "pre_clip_grad_norm": 3.0,
            }
        ),
    )
    monkeypatch.setitem(sys.modules, "base_driver", fake_base)
    monkeypatch.setitem(sys.modules, "mesh_rendering", fake_render)
    monkeypatch.setitem(sys.modules, "train_core", fake_train)
    monkeypatch.setattr(driver, "check", lambda record: Path("capture.pt"))
    torch = SimpleNamespace(
        load=lambda *args, **kwargs: {
            "source": source,
            "source_geometry": {"source": 1},
        },
        cuda=SimpleNamespace(
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 10,
            max_memory_reserved=lambda: 20,
            memory_allocated=lambda: 5,
            memory_reserved=lambda: 8,
        ),
    )
    return torch, optimizer


def test_scratch_executes_update_allocates_adam_and_records_memory(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver, _, _, _ = modules
    torch, _ = scratch_modules(monkeypatch, driver)
    protocol_value = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    guard = SimpleNamespace(
        resources=lambda protocol, admission: {"own_bytes": 30 << 30}
    )
    payload = {"scratch_train_id": "train-long", "cases": [{"id": "train-long"}]}
    captures = {"train-long": {"file": {"path": "ignored"}}}
    progress: list[Any] = []
    result = driver._scratch(
        object(),
        FakeAdapter(),
        protocol_value,
        payload,
        captures,
        torch,
        guard,
        progress.append,
    )
    assert result["passed"] is True
    assert result["weights_discarded"] is True
    assert result["optimizer_state_tensor_entries"] == 3
    assert result["row"]["input_cache_gradient_norm"] > 0
    assert progress == [{"stage": "scratch_update", "completed": 1, "total": 1}]


def test_scratch_fails_closed_at_process_cap(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver, _, _, _ = modules
    torch, _ = scratch_modules(monkeypatch, driver)
    protocol_value = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    guard = SimpleNamespace(
        resources=lambda protocol, admission: {"own_bytes": (43 << 30) + 1}
    )
    with pytest.raises(ValueError, match="memory or Adam-state"):
        driver._scratch(
            object(),
            FakeAdapter(),
            protocol_value,
            {"scratch_train_id": "x", "cases": [{"id": "x"}]},
            {"x": {"file": {}}},
            torch,
            guard,
            lambda row: None,
        )


def test_scratch_rejects_transient_over_cap_even_if_final_sample_is_lower(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver, _, _, _ = modules
    torch, _ = scratch_modules(monkeypatch, driver)
    samples = iter([40 << 30, 44 << 30, 42 << 30])

    def resources(protocol: Any, admission: bool) -> dict[str, int]:
        del admission
        value = next(samples, 42 << 30)
        if value > protocol["memory_preflight"]["process_ceiling_bytes"]:
            raise ValueError("native process exceeded its memory ceiling")
        return {"own_bytes": value}

    protocol_value = {
        "memory_preflight": {
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    with pytest.raises(ValueError, match="sampler failed closed"):
        driver._scratch(
            object(),
            FakeAdapter(),
            protocol_value,
            {"scratch_train_id": "x", "cases": [{"id": "x"}]},
            {"x": {"file": {}}},
            torch,
            SimpleNamespace(resources=resources),
            lambda row: None,
        )


def test_base_helper_is_bound_to_phi_source_and_granite_target(modules: Any) -> None:
    del modules
    base = load("base_driver_contract", HERE / "base_driver.py")
    assert (base.SOURCE_ALIAS, base.TARGET_ALIAS) == ("phi3", "granite")
    assert (base.SOURCE_LAYERS, base.SOURCE_WIDTH) == (32, 6144)
    assert base.ARMS == [
        "native_cached",
        "mapped_correct_source",
        "physical_source_zero",
        "shuffled_source",
        "frozen_untrained_mapper",
    ]
