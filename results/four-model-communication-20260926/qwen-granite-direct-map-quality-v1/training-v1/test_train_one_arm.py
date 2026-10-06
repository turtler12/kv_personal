from __future__ import annotations

import importlib.util
import hashlib
from pathlib import Path
import sys
import types
from typing import Any
import weakref

import pytest


HERE = Path(__file__).resolve().parent
DRIVER = HERE / "train_one_arm.py"
ROOT = HERE.parents[1]


def load() -> Any:
    spec = importlib.util.spec_from_file_location("direct_map_one_arm_test", DRIVER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def schedule(subject) -> list[dict[str, Any]]:
    return [
        {"step": index, "epoch": 1, "case_id": f"case-{index:04d}"}
        for index in range(1, 961)
    ]


def test_validate_inputs_requires_exact_960_and_historical_binding() -> None:
    subject = load()
    rows = schedule(subject)

    class Phase:
        @staticmethod
        def canonical(value):
            return subject.SCHEDULE_SHA256 if value == rows else "bad"

    validated = {
        "schedule": rows,
        "indexed": {row["case_id"]: {} for row in rows},
        "source_manifest": {"records": [{"case_id": row["case_id"]} for row in rows]},
        "historical_control": {"path": "/control.json", "bytes": 1, "sha256": "a" * 64},
        "starting_accepted_stat": {"path": "/start"},
        "seeded_accepted_stat": {"path": "/seed"},
    }
    subject.validate_inputs(validated, Phase)
    validated["schedule"] = rows[:-1]
    with pytest.raises(subject.OneArmTrainingError, match="TRAIN960"):
        subject.validate_inputs(validated, Phase)


class FakeTensor:
    def __init__(self, values: list[int] | None = None):
        self._values = values or []

    def tolist(self):
        return list(self._values)


def test_checkpoint_payload_is_single_direct_endpoint_and_truthful() -> None:
    subject = load()

    class Phase:
        CONTROL = "pure_kl_control"
        DIMENSIONS = {"target_layers": 40}

        @staticmethod
        def _plain_cpu_state(_adapter, _torch, arm):
            assert arm == Phase.CONTROL
            return {"selected": FakeTensor(list(subject.DIRECT_MAP))}

    payload = subject.checkpoint_payload(
        object(),
        phase=Phase,
        torch=object(),
        historical_control={"path": "/control", "bytes": 1, "sha256": "a" * 64},
        initialization_proof={"strict_common_state_loaded": True},
        rng_reset_proof={"seed": subject.SEED},
    )
    assert payload["label"] == "direct_map_endpoint_03456"
    assert payload["mapping"] == "direct_primary_monotone"
    assert payload["mapping_sha256"] == subject.MAP_SHA256
    assert payload["objective"] == "pure_kl"
    assert payload["step"] == 3456 and payload["optimizer_steps"] == 960
    assert payload["fresh_optimizer"] is True
    assert payload["optimizer_state_resumed"] is False


def test_source_declares_accepted_n_seams_without_control_retraining() -> None:
    source = DRIVER.read_text()
    assert "phase.forward_backward(" in source
    assert "phase.load_verified_torch(" in source
    assert "phase.load_source(" in source
    assert "initializer.reset_rng_then_construct(" in source
    assert "initializer.load_common_state_with_direct_map(" in source
    assert "arm=phase.CONTROL" in source
    assert '"cache_supervision_contribution") != 0.0' in source
    assert "for arm in" not in source
    assert 'historical_tensor_files_hashed": 0' in source


def test_declared_reuse_pins_match_actual_approved_modules() -> None:
    subject = load()
    phase = (
        ROOT / "qwen-granite-cache-supervision-v1" / "training-v1" / "training_phase.py"
    )
    initializer = HERE / "direct_map_initialization.py"
    assert (
        hashlib.sha256(phase.read_bytes()).hexdigest() == subject.TRAINING_PHASE_SHA256
    )
    assert (
        hashlib.sha256(initializer.read_bytes()).hexdigest()
        == subject.INITIALIZER_SHA256
    )


def test_checkpoint_rejects_any_nonfrozen_map() -> None:
    subject = load()

    class Phase:
        CONTROL = "pure_kl_control"
        DIMENSIONS = {}

        @staticmethod
        def _plain_cpu_state(_adapter, _torch, _arm):
            return {"selected": FakeTensor([0] * 40)}

    with pytest.raises(subject.OneArmTrainingError, match="direct map changed"):
        subject.checkpoint_payload(
            object(),
            phase=Phase,
            torch=object(),
            historical_control={"path": "/control", "bytes": 1, "sha256": "a" * 64},
            initialization_proof={},
            rng_reset_proof={},
        )


def test_direct_map_and_pure_kl_proofs_are_exact() -> None:
    subject = load()
    assert len(subject.DIRECT_MAP) == 40
    assert subject.DIRECT_MAP[0] == 0
    subject._validate_initialization_proofs(
        {
            "schema": "qwen-granite-direct-map-initialization-proof/v1",
            "strict_common_state_loaded": True,
            "override_stage": "cpu-before-device-optimizer-forward",
            "changed_state_entries": ["selected"],
            "selected": {
                "shape": [40],
                "dtype": "torch.int64",
                "device": "cpu",
                "source0_anchor": True,
                "canonical_map_sha256": subject.MAP_SHA256,
            },
        },
        {
            "schema": "qwen-granite-direct-map-rng-reset-proof/v1",
            "seed": subject.SEED,
            "lifecycle_boundary": "before-runtime-and-adapter-construction",
        },
    )

    class Objective:
        @staticmethod
        def specification(label):
            assert label == "pure_kl_control"
            return {
                "label": label,
                "ce_weight": 0.0,
                "kl_weight": 1.0,
                "normalized_prefix_cache_mse_weight": 0.0,
                "weight_sweep": False,
            }

    subject._validate_pure_kl(
        {
            "objective": Objective.specification("pure_kl_control"),
            "cache_supervision_contribution": 0.0,
            "objective_arithmetic_raw_equal": True,
            "scored_tokens": 64,
        },
        Objective,
    )
    with pytest.raises(subject.OneArmTrainingError, match="pure-KL"):
        subject._validate_pure_kl(
            {
                "objective": Objective.specification("pure_kl_control"),
                "cache_supervision_contribution": 0.02,
                "objective_arithmetic_raw_equal": True,
                "scored_tokens": 64,
            },
            Objective,
        )


def execution_fixture(subject, tmp_path: Path, monkeypatch, *, fail_resource=False):
    torch = pytest.importorskip("torch")
    events: list[str] = []
    updates: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []
    keepalive_ref: list[weakref.ReferenceType[Any]] = []
    monkeypatch.setattr(subject.gc, "collect", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    output = tmp_path / "run-v1"
    output.mkdir()

    class Adapter(torch.nn.Module):
        def __init__(self, **_dimensions):
            super().__init__()
            events.append("adapter-construct")
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            self.register_buffer("selected", torch.arange(40, dtype=torch.int64))

        def to(self, *args, **kwargs):
            if args and str(args[0]).startswith("cuda"):
                events.append("adapter-cuda")
                return self
            return super().to(*args, **kwargs)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([2.0]), requires_grad=False)
            self.eval()

    runtime = types.SimpleNamespace(model=Model())

    class Source:
        ndim = 3
        requires_grad = False
        grad = None
        _version = 0

        def is_floating_point(self):
            return True

        def to(self, device):
            assert device == "cuda:0"
            return self

    class Keepalive:
        pass

    rows = schedule(subject)
    source_records = [
        {
            "case_id": row["case_id"],
            "file": {"path": f"/source/{row['case_id']}.pt"},
            "stat_identity": {"case_id": row["case_id"]},
        }
        for row in rows
    ]

    class Phase:
        UPDATES = subject.UPDATES
        PRIOR_UPDATES = subject.PRIOR_UPDATES
        CUMULATIVE_UPDATES = subject.CUMULATIVE_UPDATES
        SCHEDULE_SHA256 = subject.SCHEDULE_SHA256
        CONTROL = "pure_kl_control"
        DIMENSIONS = {"target_layers": 40}
        BASE_PARAMETERS = 1

        @staticmethod
        def canonical(value):
            return subject.SCHEDULE_SHA256 if value == rows else "bad"

        @staticmethod
        def resource_row(_config, _torch, stage):
            return {"stage": stage}

        @staticmethod
        def stat_check(binding):
            events.append("stat:" + binding["role"])
            return Path(binding["path"])

        @staticmethod
        def verify_stat_identity(path, identity):
            events.append("verify:" + path.name)
            return dict(identity)

        @staticmethod
        def load_verified_torch(path, identity, _torch, _label):
            events.append("load-common")
            return {
                "schema": "qwen-granite-matched-fresh-coverage-training-checkpoint/v1",
                "label": "fresh_coverage_endpoint_02496",
                "step": subject.PRIOR_UPDATES,
                "state_dict": {
                    "weight": torch.tensor([1.0]),
                    "selected": torch.arange(40, dtype=torch.int64),
                },
            }, dict(identity)

        @staticmethod
        def load_source(record, _torch):
            events.append("load-source")
            return {
                "source": Source(),
                "source_geometry": {"case": record["case_id"]},
            }

        @staticmethod
        def forward_backward(
            _runtime, adapter, _source, _plan, _rendered, _modules, _torch, **kwargs
        ):
            assert kwargs["arm"] == Phase.CONTROL
            adapter.weight.square().sum().backward()
            keepalive = Keepalive()
            keepalive_ref[:] = [weakref.ref(keepalive)]
            events.append("backward")
            return {
                "objective": {
                    "label": Phase.CONTROL,
                    "ce_weight": 0.0,
                    "kl_weight": 1.0,
                    "normalized_prefix_cache_mse_weight": 0.0,
                    "weight_sweep": False,
                },
                "cache_supervision_contribution": 0.0,
                "objective_arithmetic_raw_equal": True,
                "scored_tokens": 64,
                "_keepalive": keepalive,
            }

        @staticmethod
        def training_update_row(row, measured):
            return {**row, **measured}

        @staticmethod
        def optimizer_state_proof(optimizer, _adapter, _torch, step):
            assert optimizer.state
            assert all(
                float(value["step"].item()) == step
                for value in optimizer.state.values()
            )
            events.append(f"optimizer-proof:{step}")
            return {"step": step}

        @staticmethod
        def _plain_cpu_state(adapter, _torch, _arm):
            return {
                "weight": adapter.weight.detach().cpu(),
                "selected": adapter.selected.cpu(),
            }

    class Initializer:
        DIRECT_MAP_SHA256 = subject.MAP_SHA256

        @staticmethod
        def reset_rng_then_construct(constructor, *, torch, seed):
            assert seed == subject.SEED
            events.append("rng-reset")
            return constructor(), {
                "schema": "qwen-granite-direct-map-rng-reset-proof/v1",
                "seed": seed,
                "lifecycle_boundary": "before-runtime-and-adapter-construction",
            }

        @staticmethod
        def load_common_state_with_direct_map(adapter, state, *, torch):
            events.append("strict-load-map")
            adapter.load_state_dict(state, strict=True)
            adapter.selected.copy_(torch.tensor(subject.DIRECT_MAP, dtype=torch.int64))
            return {
                "schema": "qwen-granite-direct-map-initialization-proof/v1",
                "strict_common_state_loaded": True,
                "override_stage": "cpu-before-device-optimizer-forward",
                "changed_state_entries": ["selected"],
                "selected": {
                    "shape": [40],
                    "dtype": "torch.int64",
                    "device": "cpu",
                    "source0_anchor": True,
                    "canonical_map_sha256": subject.MAP_SHA256,
                },
            }

    class AdamW(torch.optim.AdamW):
        def step(self, *args, **kwargs):
            assert keepalive_ref and keepalive_ref[0]() is not None
            events.append("optimizer-step")
            return super().step(*args, **kwargs)

    def build_optimizer(adapter, _torch):
        events.append("optimizer-construct")
        return AdamW(
            adapter.parameters(),
            lr=1e-5,
            eps=1e-6,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            foreach=False,
        )

    modules = {
        "training_phase": Phase,
        "direct_map_initialization": Initializer,
        "selected_layer_training": types.SimpleNamespace(
            build_bf16_runtime=lambda *_args, **_kwargs: (
                events.append("runtime-construct") or runtime
            )
        ),
        "mesh_adapter": types.SimpleNamespace(PositionAwareAdapter=Adapter),
        "mesh_rendering": types.SimpleNamespace(
            alignment_plan=lambda *_args, **_kwargs: {"plan": True}
        ),
        "fit_probe": types.SimpleNamespace(
            _manifest=lambda *_args: {"manifest": "accepted"},
            _render=lambda *_args: {"geometry": "target"},
            _cleanup=lambda *_args: (events.append("cleanup") or {"strict_zero": True}),
        ),
        "train_core": types.SimpleNamespace(build_optimizer=build_optimizer),
        "roster_runtime": types.SimpleNamespace(
            _validate_execution_domain=lambda *_args: events.append("domain-check")
        ),
        "continuation_scoring": object(),
        "mesh_architectures": object(),
        "objective_switch": types.SimpleNamespace(
            specification=lambda label: {
                "label": label,
                "ce_weight": 0.0,
                "kl_weight": 1.0,
                "normalized_prefix_cache_mse_weight": 0.0,
                "weight_sweep": False,
            }
        ),
    }
    validated = {
        "schedule": rows,
        "indexed": {row["case_id"]: {} for row in rows},
        "source_manifest": {"records": source_records},
        "historical_control": {
            "path": "/control",
            "bytes": 1,
            "sha256": "a" * 64,
        },
        "starting_accepted_stat": {"role": "starting"},
        "seeded_accepted_stat": {"role": "seeded"},
        "frozen_manifest": {"models": {"granite": {}}},
        "accepted_target_model_manifest": {"manifest": "accepted"},
    }
    config = {
        "starting_checkpoint": {"role": "starting", "path": "/start.pt"},
        "seeded_control_checkpoint": {"role": "seeded", "path": "/seed.pt"},
        "inner_timeout_seconds": 10_000,
    }

    def endpoint_writer(payload, _arm_dir):
        events.append("endpoint")
        assert payload["state_dict"]["selected"].tolist() == list(subject.DIRECT_MAP)
        return {"checkpoint": {"path": "/new.pt", "bytes": 1, "sha256": "b" * 64}}

    def resource_sink(row):
        resources.append(dict(row))
        if fail_resource and row["stage"].endswith("update-1"):
            raise ValueError("injected resource failure")

    return {
        "torch": torch,
        "events": events,
        "updates": updates,
        "resources": resources,
        "modules": modules,
        "validated": validated,
        "config": config,
        "output": output,
        "endpoint_writer": endpoint_writer,
        "resource_sink": resource_sink,
    }


def test_train_one_arm_executes_exact_single_960_update_lifecycle(
    tmp_path: Path, monkeypatch
) -> None:
    subject = load()
    fixture = execution_fixture(subject, tmp_path, monkeypatch)
    result = subject.train_one_arm(
        config=fixture["config"],
        validated=fixture["validated"],
        modules=fixture["modules"],
        torch=fixture["torch"],
        transformers=object(),
        output=fixture["output"],
        endpoint_writer=fixture["endpoint_writer"],
        update_sink=lambda row: fixture["updates"].append(dict(row)),
        resource_sink=fixture["resource_sink"],
    )
    events = fixture["events"]
    assert events.index("rng-reset") < events.index("runtime-construct")
    assert events.index("rng-reset") < events.index("adapter-construct")
    assert events.index("strict-load-map") < events.index("adapter-cuda")
    assert events.index("adapter-cuda") < events.index("optimizer-construct")
    assert len(fixture["updates"]) == 960
    assert len(fixture["resources"]) == 961
    assert events.count("optimizer-step") == 960
    assert events.count("load-source") == 960
    assert events.count("endpoint") == 1
    assert events.count("cleanup") == 1
    assert "optimizer-proof:1" in events and "optimizer-proof:960" in events
    assert result["updates"] == 960
    assert result["endpoints_written"] == 1
    assert result["historical_tensor_files_hashed"] == 0
    assert result["strict_zero_cleanup"] is True


def test_train_one_arm_post_step_failure_preserves_primary_and_cleans_runtime(
    tmp_path: Path, monkeypatch
) -> None:
    subject = load()
    fixture = execution_fixture(subject, tmp_path, monkeypatch, fail_resource=True)
    with pytest.raises(ValueError, match="injected resource failure"):
        subject.train_one_arm(
            config=fixture["config"],
            validated=fixture["validated"],
            modules=fixture["modules"],
            torch=fixture["torch"],
            transformers=object(),
            output=fixture["output"],
            endpoint_writer=fixture["endpoint_writer"],
            update_sink=lambda row: fixture["updates"].append(dict(row)),
            resource_sink=fixture["resource_sink"],
        )
    assert fixture["events"].count("optimizer-step") == 1
    assert "endpoint" not in fixture["events"]
    assert fixture["events"].count("cleanup") == 1
