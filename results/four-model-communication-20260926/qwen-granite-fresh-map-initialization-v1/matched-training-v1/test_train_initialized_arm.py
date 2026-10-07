from __future__ import annotations

import importlib.util
from pathlib import Path
import types
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load(ROOT / "train_initialized_arm.py", "train_initialized_arm_test")


class Scalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def detach(self) -> "Scalar":
        return self

    def cpu(self) -> "Scalar":
        return self

    def item(self) -> float:
        return self.value


class Parameter:
    requires_grad = True

    def detach(self) -> "Parameter":
        return self

    def to(self, _device: str) -> "Parameter":
        return self


class Adapter:
    def __init__(self) -> None:
        self.parameter = Parameter()
        self.training = False

    def parameters(self) -> list[Parameter]:
        return [self.parameter]

    def state_dict(self) -> dict[str, Parameter]:
        return {"weight": self.parameter}

    def to(self, *_args: Any, **_kwargs: Any) -> "Adapter":
        return self

    def train(self) -> "Adapter":
        self.training = True
        return self

    def eval(self) -> "Adapter":
        self.training = False
        return self

    def requires_grad_(self, value: bool) -> "Adapter":
        self.parameter.requires_grad = value
        return self


class AdamW:
    def __init__(self, adapter: Adapter) -> None:
        self.param_groups = [
            {
                "params": adapter.parameters(),
                "lr": 1e-5,
                "eps": 1e-6,
                "weight_decay": 0.01,
                "betas": (0.9, 0.999),
                "foreach": False,
            }
        ]
        self.state: dict[str, Any] = {}
        self.steps = 0

    def zero_grad(self, **_kwargs: Any) -> None:
        return None

    def step(self) -> None:
        self.steps += 1
        self.state["started"] = True


class Source:
    def to(self, _device: str) -> "Source":
        return self


class Runtime:
    def __init__(self) -> None:
        self.model = object()


class FakeTorch:
    float32 = "float32"

    def __init__(self) -> None:
        self.cuda = types.SimpleNamespace(
            manual_seed_all=lambda _seed: None,
            synchronize=lambda: None,
            empty_cache=lambda: None,
        )
        self.nn = types.SimpleNamespace(
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args: Scalar(2.0))
        )

    @staticmethod
    def manual_seed(_seed: int) -> None:
        return None

    @staticmethod
    def isfinite(_value: Any) -> bool:
        return True


@pytest.fixture
def harness(tmp_path: Path) -> dict[str, Any]:
    schedule = [
        {"step": step, "epoch": 1, "case_id": f"case-{step}"} for step in range(1, 961)
    ]
    records = [
        {
            "case_id": row["case_id"],
            "file": {"path": f"/source/{row['case_id']}.pt"},
            "stat_identity": {"case": row["case_id"]},
            "source_geometry": {},
        }
        for row in schedule
    ]
    indexed = {row["case_id"]: {"id": row["case_id"]} for row in schedule}
    updates: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []
    pure_calls: list[str] = []
    cleanup: list[str] = []
    optimizer: list[AdamW] = []
    model_manifest = {"model": "frozen"}
    phase = types.SimpleNamespace(
        load_source=lambda _row, _torch: {"source": Source(), "source_geometry": {}},
        verify_stat_identity=lambda _path, accepted: accepted,
        resource_row=lambda _config, _torch, stage: {"stage": stage},
        training_update_row=lambda schedule_row, measured: {**schedule_row, **measured},
        optimizer_state_proof=lambda value, _adapter, _torch, step: {
            "step": step,
            "updates": value.steps,
        },
    )

    def build_optimizer(adapter: Adapter, _torch: Any) -> AdamW:
        value = AdamW(adapter)
        optimizer.append(value)
        return value

    def pure(*_args: Any, arm: str, **_kwargs: Any) -> dict[str, Any]:
        pure_calls.append(arm)
        return {
            "loss_raw_equal_kl": True,
            "teacher_use_cache": False,
            "teacher_cache_materialized": False,
            "native_prefix_content_used": False,
            "cache_mse_computed": False,
            "cache_supervision_contribution": 0.0,
            "_keepalive": object(),
        }

    modules = {
        "reference_training_phase": phase,
        "pure_kl_training": types.SimpleNamespace(forward_backward_pure_kl=pure),
        "selected_layer_training": types.SimpleNamespace(
            build_bf16_runtime=lambda *_a, **_k: Runtime()
        ),
        "mesh_adapter": object(),
        "mesh_rendering": types.SimpleNamespace(
            alignment_plan=lambda *_a, **_k: object()
        ),
        "fit_probe": types.SimpleNamespace(
            _manifest=lambda *_a: model_manifest,
            _render=lambda _runtime, _case, _rendering: {"geometry": {}},
            _cleanup=lambda _torch, _roster, _runtime, _path: (
                cleanup.append("cleanup") or {"strict_zero": True}
            ),
        ),
        "train_core": types.SimpleNamespace(build_optimizer=build_optimizer),
        "roster_runtime": types.SimpleNamespace(
            _validate_execution_domain=lambda *_a: None
        ),
        "continuation_scoring": object(),
        "mesh_architectures": object(),
    }
    return {
        "config": {"inner_timeout_seconds": 10_000},
        "validated": {
            "mapping_sha256": dict(subject.MAP_SHA256),
            "schedule": schedule,
            "training_source_manifest": {"records": records},
            "indexed": indexed,
            "frozen_manifest": {"models": {"granite": {}}},
            "accepted_target_model_manifest": model_manifest,
        },
        "modules": modules,
        "torch": FakeTorch(),
        "output": tmp_path,
        "updates": updates,
        "resources": resources,
        "pure_calls": pure_calls,
        "cleanup": cleanup,
        "optimizers": optimizer,
    }


def test_executes_exact_960_update_fresh_optimizer_lifecycle(
    harness: dict[str, Any],
) -> None:
    arm = subject.ARMS[0]
    adapter = Adapter()
    manifest = {"state": "initialized"}
    endpoints: list[dict[str, Any]] = []
    result = subject.train_initialized_arm(
        arm=arm,
        adapter=adapter,
        initialization_manifest=manifest,
        config=harness["config"],
        validated=harness["validated"],
        modules=harness["modules"],
        torch=harness["torch"],
        transformers=object(),
        output=harness["output"],
        endpoint_writer=lambda payload, _path: (
            endpoints.append(dict(payload)) or {"checkpoint": {"sha256": "a" * 64}}
        ),
        update_sink=harness["updates"].append,
        resource_sink=harness["resources"].append,
        adapter_manifest=lambda _adapter: manifest,
    )
    assert len(harness["updates"]) == 960
    assert [row["step"] for row in harness["updates"]] == list(range(1, 961))
    assert harness["pure_calls"] == [arm] * 960
    assert len(harness["resources"]) == 962
    assert harness["optimizers"][0].steps == 960
    assert endpoints[0]["label"] == f"{arm}_endpoint_00960"
    assert result["updates"] == 960
    assert result["endpoints_written"] == 1
    assert result["historical_tensor_files_hashed"] == 0
    assert result["strict_zero_cleanup"] is True
    assert harness["cleanup"] == ["cleanup"]


def test_injected_forward_failure_preserves_primary_and_cleans_runtime(
    harness: dict[str, Any],
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("forward-primary")

    harness["modules"]["pure_kl_training"].forward_backward_pure_kl = fail
    with pytest.raises(RuntimeError, match="forward-primary"):
        subject.train_initialized_arm(
            arm=subject.ARMS[1],
            adapter=Adapter(),
            initialization_manifest={"state": "initialized"},
            config=harness["config"],
            validated=harness["validated"],
            modules=harness["modules"],
            torch=harness["torch"],
            transformers=object(),
            output=harness["output"],
            endpoint_writer=lambda _payload, _path: {},
            update_sink=harness["updates"].append,
            resource_sink=harness["resources"].append,
            adapter_manifest=lambda _adapter: {"state": "initialized"},
        )
    assert harness["cleanup"] == ["cleanup"]
    assert not harness["updates"]


def test_recipient_change_rejects_before_endpoint_publication(
    harness: dict[str, Any],
) -> None:
    manifests = iter(({"model": "frozen"}, {"model": "changed"}))
    harness["modules"]["fit_probe"]._manifest = lambda *_args: next(manifests)
    endpoints: list[dict[str, Any]] = []
    with pytest.raises(subject.InitializedArmTrainingError, match="model changed"):
        subject.train_initialized_arm(
            arm=subject.ARMS[0],
            adapter=Adapter(),
            initialization_manifest={"state": "initialized"},
            config=harness["config"],
            validated=harness["validated"],
            modules=harness["modules"],
            torch=harness["torch"],
            transformers=object(),
            output=harness["output"],
            endpoint_writer=lambda payload, _path: (
                endpoints.append(dict(payload)) or {}
            ),
            update_sink=harness["updates"].append,
            resource_sink=harness["resources"].append,
            adapter_manifest=lambda _adapter: {"state": "initialized"},
        )
    assert endpoints == []
    assert harness["cleanup"] == ["cleanup"]
