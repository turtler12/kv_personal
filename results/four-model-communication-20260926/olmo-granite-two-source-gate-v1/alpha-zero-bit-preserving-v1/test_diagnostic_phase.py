from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
FAILURE = STUDY / "feasibility-receipt-contract-v1/identity-failure-evidence-v1.json"


def load(name: str = "alpha_zero_diagnostic") -> Any:
    path = HERE / "diagnostic_phase.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding(module: Any, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": module.sha256(path),
    }


def lineage_config(module: Any) -> dict[str, Any]:
    prior = STUDY / "alpha-zero-cleanup-contract-v1"
    files = {
        "bit_preservation_amendment": HERE / "BIT-PRESERVATION-AMENDMENT.md",
        "bit_preservation_approval": HERE / "bit-preservation-plan-review-v1.json",
        "prior_diagnostic_result": prior / "retrieved-diagnostic-v1/run-v1/result.json",
        "prior_diagnostic_closure": prior / "diagnostic-physical-closure-v1.json",
        "prior_diagnostic_acceptance": prior
        / "diagnostic-independent-acceptance-v1.json",
        "prior_control": prior / "retrieved-diagnostic-v1/run-v1/arms/control.json",
        "prior_treatment": prior / "retrieved-diagnostic-v1/run-v1/arms/treatment.json",
    }
    return {key: binding(module, path) for key, path in files.items()}


def execute_fixture(
    module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    mutation: str | None = None,
) -> tuple[Path, list[str]]:
    import torch

    class Adapter(torch.nn.Module):
        def __init__(self, **_dimensions: Any) -> None:
            super().__init__()
            self.encoder = torch.nn.Parameter(torch.ones(40, 2, 1))
            self.dimensions = {"source_layers": 32, "source_width": 1}
            self.register_buffer("selected", torch.zeros(40, dtype=torch.long))
            self.decoder = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.bias = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.residual_down = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.residual_up = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.film_scale_weight = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.film_scale_bias = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.film_shift_weight = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.film_shift_bias = torch.nn.Parameter(torch.ones(40, 1, 1))
            self.register_buffer("x_mean", torch.zeros(40, 1, 2))
            self.register_buffer("x_scale", torch.ones(40, 1, 2))

        def features(self, source: Any) -> Any:
            primary = source[:1].expand(40, -1, -1)
            return torch.cat((primary, primary), -1)

        def align_latent(self, encoded: Any, _plan: Any) -> Any:
            return encoded

        def decode(self, aligned: Any) -> Any:
            value = aligned * self.decoder + self.bias
            for parameter in (
                self.residual_down,
                self.residual_up,
                self.film_scale_weight,
                self.film_scale_bias,
                self.film_shift_weight,
                self.film_shift_bias,
            ):
                value = value + parameter
            return value

    class GatedAdapter(Adapter):
        def install_gate(self, _secondary: Any) -> None:
            self.alpha = torch.nn.Parameter(torch.zeros(40, dtype=torch.float32))
            self.register_buffer("secondary_selected", torch.ones(40, dtype=torch.long))

        def features(self, source: Any) -> Any:
            primary = source[:1].expand(40, -1, -1)
            secondary = source[1:2].expand(40, -1, -1)
            gated = primary + self.alpha[:, None, None] * (secondary - primary)
            return torch.cat((gated, primary), -1)

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            self.eval()

        def forward(
            self, *, input_ids: Any, past_key_values: Any = None, **_kw: Any
        ) -> Any:
            if past_key_values is None:
                logits = torch.zeros(1, 64, 4)
            else:
                value = past_key_values[0][0].sum()
                weights = torch.tensor([0.0, 0.01, -0.01, 0.02]).reshape(1, 1, 4)
                logits = (value * weights).expand(1, 64, 4)
            return SimpleNamespace(logits=logits)

    class Runtime:
        def __init__(self) -> None:
            self.model = Model()
            self.trace: list[dict[str, Any]] = []
            self.alias = "granite"
            self.identity = "target"
            self.model_artifacts_sha256 = "artifact"
            self._native_prefix_length = 0
            self._forward_purpose = None

        @staticmethod
        def ids(values: Any) -> Any:
            return torch.tensor([[value % 4 for value in values]], dtype=torch.long)

    class SourceProxy:
        def __init__(self, value: Any) -> None:
            self.value = value

        def to(self, _device: str) -> Any:
            return self.value

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {"granite": {}}}))
    checkpoint = tmp_path / "initializer.pt"
    checkpoint.write_bytes(b"initializer")
    source_file = tmp_path / "source.pt"
    source_file.write_bytes(b"source")
    config_path = tmp_path / "config.json"
    output = tmp_path / "attempt-v1/run-v1"
    config = {
        "output_root": str(tmp_path / "attempt-v1"),
        "cuda": {
            "gpu_uuid": "GPU-fixed",
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "protected_pid": 68068,
        },
        "manifest": binding(module, manifest),
        "initialized_checkpoint": binding(module, checkpoint),
        "primary_mapping": {},
    }
    config_path.write_text(json.dumps(config))
    checkpoint_stat = {"path": str(checkpoint), "bytes": checkpoint.stat().st_size}
    source_stat = {"path": str(source_file), "bytes": source_file.stat().st_size}
    source_calls = 0
    cleanup_calls: list[str] = []

    def stat_identity(path: Path) -> dict[str, Any]:
        nonlocal source_calls
        if path == checkpoint:
            if mutation == "initializer":
                return {**checkpoint_stat, "bytes": checkpoint.stat().st_size + 1}
            return checkpoint_stat
        if path == source_file:
            source_calls += 1
            if mutation == "source" and source_calls > 1:
                return {**source_stat, "bytes": source_file.stat().st_size + 1}
            return source_stat
        raise AssertionError(path)

    def cleanup(_torch: Any, _roster: Any, _runtime: Any, path: Path) -> dict[str, Any]:
        value = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        helper = module.load_module(
            "actual_alpha_cleanup_helper",
            STUDY.parent / "olmo-granite-adapter-fit-v1/fit_probe.py",
        )
        helper._cleanup(
            _torch, SimpleNamespace(_final_cleanup=lambda *_args: value), _runtime, path
        )
        cleanup_calls.append(path.stem)
        return value

    def resource_row(
        _config: Any, _guard: Any, _torch: Any, stage: str
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "gpu": {"uuid": "GPU-fixed", "free_bytes": 1, "total_bytes": 2},
            "host_memory": {"available_bytes": 1, "process_rss_bytes": 1},
            "processes": [
                {"pid": 68068, "used_bytes": 2},
                {"pid": os.getpid(), "used_bytes": 3},
            ],
            "own_bytes": 3,
            "free_disk_bytes": 1,
            "unix": 1.0,
            "allocated_bytes": 1,
            "reserved_bytes": 2,
            "peak_allocated_bytes": 2,
            "peak_reserved_bytes": 3,
        }

    roster = SimpleNamespace(_validate_execution_domain=lambda *_args: None)
    fit_probe = SimpleNamespace(
        _manifest=lambda *_args: {"frozen": True},
        resource_row=resource_row,
        _render=lambda *_args: {
            "prefix_ids": list(range(module.TARGET_TOKENS)),
            "continuation_ids": list(range(65)),
            "target_ids": list(range(1, 65)),
            "geometry": {},
        },
        _cleanup=cleanup,
    )
    mods = {
        "resource_guard": SimpleNamespace(
            resources=lambda *_args, **_kw: {"admitted": True}
        ),
        "roster_runtime": roster,
        "selected_layer_training": SimpleNamespace(
            build_bf16_runtime=lambda *_args, **_kw: Runtime(),
            mapped_adapter_class=lambda *_args: Adapter,
        ),
        "mesh_adapter": SimpleNamespace(PositionAwareAdapter=object),
        "mesh_rendering": SimpleNamespace(alignment_plan=lambda *_args, **_kw: {}),
        "mesh_architectures": SimpleNamespace(
            content_to_cache=lambda decoded, _model: [(decoded, decoded)],
            cache_pairs=lambda cache: cache,
        ),
        "continuation_scoring": SimpleNamespace(
            validate_execution=lambda *_args, **_kw: {"validated": True}
        ),
        "fit_probe": fit_probe,
    }

    def load_source(*_args: Any) -> dict[str, Any]:
        observed = stat_identity(source_file)
        if observed != source_stat:
            raise module.DiagnosticPhaseError("source changed before diagnostic")
        return {
            "source": SourceProxy(torch.ones(32, module.SOURCE_TOKENS, 1)),
            "source_geometry": {},
        }

    base = SimpleNamespace(
        load_helpers=lambda _config: mods,
        TARGET_IDENTITY="target",
        TARGET_ARTIFACT="artifact",
        DIMENSIONS={},
        gated_adapter_class=lambda *_args: GatedAdapter,
        stat_check=lambda _value: checkpoint,
        stat_identity=stat_identity,
        load_initialized_checkpoint=lambda *_args: {"state_dict": {}},
        load_adapter_initializer_on_cuda=lambda *_args: None,
        parameter_versions=lambda adapter: {
            name: int(value._version) for name, value in adapter.named_parameters()
        },
        load_source=load_source,
    )
    inputs = {
        "initialized_manifest": {},
        "secondary_mapping": list(range(40)),
        "checkpoint_identities": {str(checkpoint): checkpoint_stat},
        "source_records": {
            module.CASE_ID: {
                "file": {"path": str(source_file)},
                "stat_identity": source_stat,
            }
        },
        "indexed": {module.CASE_ID: {"id": module.CASE_ID}},
    }
    monkeypatch.setattr(
        module,
        "validate_config",
        lambda *_args: {
            "base": base,
            "gate_helper": module.load_module(
                "fixture_exact_zero", HERE / "exact_zero_gate.py"
            ),
            "predecessor": config,
            "inputs": inputs,
            "probe": {},
            "preserved_control": module.preserved_control(
                json.loads(FAILURE.read_text())
            ),
        },
    )
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-fixed")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_args: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_args: SimpleNamespace(total_memory=80 << 30),
    )
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda *_args: None
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *_args: None)
    try:
        module.execute(config_path, module.sha256(config_path), output)
    except module.DiagnosticPhaseError:
        if mutation is None:
            raise
    return output, cleanup_calls


def test_plan_freezes_no_step_diagnostic_and_evidence() -> None:
    module = load("alpha_zero_plan")
    plan = (HERE / "PLAN.md").read_text()
    assert module.sha256(FAILURE) == module.IDENTITY_FAILURE_SHA256
    assert FAILURE.stat().st_size == 45267
    for text in (
        "exactly two isolated forward/backward arms",
        "no optimizer construction",
        "strictly below 6 GiB",
        "digest-only replay check",
        "cannot quantify its numerical distance",
        module.CASE_ID,
    ):
        assert text in plan


def test_cpu_execute_runs_two_real_autograd_arms_to_strict_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("alpha_zero_execute_happy")
    output, cleanups = execute_fixture(module, monkeypatch, tmp_path)
    result = json.loads((output / "result.json").read_text())
    control = json.loads((output / "arms/control.json").read_text())
    treatment = json.loads((output / "arms/treatment.json").read_text())
    assert cleanups == ["control", "treatment"]
    assert result["forward_backward_passes"] == 2
    assert result["optimizer_steps"] == 0
    assert result["gradient_clipping_performed"] is False
    assert result["updates"] == 0 and result["endpoints_written"] == 0
    assert set(control["boundaries"]) == set(module.FORWARD_BOUNDARIES)
    assert set(control["normal_gradients"]) == set(module.NORMAL_PARAMETERS)
    assert treatment["alpha_gradient"]["present"] is True
    assert treatment["alpha_gradient"]["finite"] is True
    assert treatment["parameter_versions_unchanged"] is True
    assert set(treatment["fresh_control_comparison"]) == {
        *module.FORWARD_BOUNDARIES,
        *(f"gradient:{name}" for name in module.NORMAL_PARAMETERS),
    }
    assert len((output / "resources.jsonl").read_text().splitlines()) == 6


def test_actual_adapter_integration_preserves_signed_zero_and_alpha_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    module = load("bit_preserving_real_adapter")
    base = module.load_module(
        "prior_gate_factory",
        STUDY / "feasibility-receipt-contract-v1/feasibility_phase.py",
    )
    monkeypatch.syspath_prepend(str(STUDY.parents[2]))
    adapter_module = importlib.import_module(
        "research.router.research.real_kv_transfer.mesh_adapter"
    )
    helper = module.load_module("tested_exact_zero", HERE / "exact_zero_gate.py")
    parent = base.gated_adapter_class(adapter_module.PositionAwareAdapter, torch)
    corrected = module.bit_preserving_adapter_class(parent, torch, helper)
    kwargs = dict(
        source_layers=2,
        source_width=3,
        target_layers=40,
        target_width=4,
        rank=2,
        residual_rank=2,
    )
    old = parent(**kwargs)
    new = corrected(**kwargs)
    for adapter in (old, new):
        adapter.selected.zero_()
        adapter.install_gate([1] * 40)
    source = torch.stack((torch.full((7, 3), -0.0), torch.ones(7, 3)))
    expected = torch.cat(
        (source[:1].expand(40, -1, -1), source[:1].expand(40, -1, -1)), -1
    )
    old_features = old.features(source)
    features = new.features(source)
    assert module.raw_digest(old_features, torch) != module.raw_digest(expected, torch)
    assert module.raw_digest(features, torch) == module.raw_digest(expected, torch)
    features.sum().backward()
    assert torch.equal(new.alpha.grad, torch.full((40,), 21.0))
    assert source.grad is None
    with torch.no_grad():
        new.alpha.fill_(-0.25)
    blended = source[:1].expand(40, -1, -1) - 0.25 * (source[1:2] - source[:1])
    assert module.raw_digest(new.features(source), torch) == module.raw_digest(
        torch.cat((blended, source[:1].expand(40, -1, -1)), -1), torch
    )
    with pytest.raises(module.DiagnosticPhaseError, match="frozen-source"):
        new.features(source.clone().requires_grad_())


def test_prior_diagnostic_lineage_cannot_be_changed(tmp_path: Path) -> None:
    module = load("bit_lineage")
    config = lineage_config(module)
    module.validate_bit_preservation_lineage(config)
    changed = tmp_path / "prior-treatment.json"
    changed.write_text("{}")
    config["prior_treatment"] = binding(module, changed)
    with pytest.raises(module.DiagnosticPhaseError, match="lineage changed"):
        module.validate_bit_preservation_lineage(config)


@pytest.mark.parametrize("mutation", ["initializer", "source"])
def test_cpu_execute_identity_tamper_aborts_before_treatment_and_cleans(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str
) -> None:
    module = load(f"alpha_zero_execute_{mutation}")
    output, cleanups = execute_fixture(module, monkeypatch, tmp_path, mutation=mutation)
    assert cleanups == ["control"]
    assert not (output / "arms/treatment.json").exists()
    assert not (output / "result.json").exists()
    assert (
        json.loads((output / "cleanups/control.json").read_text())["strict_zero"]
        is True
    )


def test_actual_preserved_control_receipt_is_exact_and_tamper_fails() -> None:
    module = load("alpha_zero_preserved")
    evidence = json.loads(FAILURE.read_text())
    control = module.preserved_control(evidence)
    assert control["case_id"] == module.CASE_ID
    assert control["first_pass"]["alpha_gradient"] == {
        "finite": True,
        "norm": 0.0,
        "present": False,
    }
    tampered = json.loads(json.dumps(evidence))
    tampered["metadata_files"]["run-v1/probes/probe-01.json"]["content"] += " "
    with pytest.raises(module.DiagnosticPhaseError, match="preserved control bytes"):
        module.preserved_control(tampered)


def test_tensor_snapshot_and_chunked_comparison_report_exact_and_numeric() -> None:
    module = load("alpha_zero_tensor")
    import torch

    control = torch.tensor([[0.0, 2.0], [-4.0, 1.0]], dtype=torch.float32)
    metadata, reference = module.tensor_snapshot(control, torch, retain=True)
    assert metadata["dtype"] == "torch.float32"
    assert metadata["shape"] == [2, 2]
    assert metadata["bytes"] == 16
    exact = module.compare_tensor(reference, control.clone(), torch, chunk_elements=2)
    assert exact == {
        "dtype_equal": True,
        "shape_equal": True,
        "raw_digest_equal": True,
        "element_mismatch_count": 0,
        "maximum_absolute_difference": 0.0,
        "relative_error": 0.0,
    }
    treatment = control.clone()
    treatment[0, 1] = 3.0
    changed = module.compare_tensor(reference, treatment, torch, chunk_elements=2)
    assert changed["raw_digest_equal"] is False
    assert changed["element_mismatch_count"] == 1
    assert changed["maximum_absolute_difference"] == 1.0
    assert changed["relative_error"] == 0.25
    with pytest.raises(module.DiagnosticPhaseError, match="dtype or shape"):
        module.compare_tensor(reference, treatment.to(torch.float64), torch)
    scalar = torch.tensor(1.0, dtype=torch.float32)
    scalar_metadata, scalar_reference = module.scalar_snapshot(
        scalar, torch, retain=True
    )
    assert scalar_metadata["shape"] == []
    assert (
        module.compare_tensor(scalar_reference, scalar.clone(), torch)[
            "raw_digest_equal"
        ]
        is True
    )


def test_cache_snapshot_preserves_component_structure() -> None:
    module = load("alpha_zero_cache")
    import torch

    cache = [
        (
            torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2),
            torch.ones(1, 1, 2, 2),
        ),
        (torch.zeros(1, 1, 2, 2), torch.full((1, 1, 2, 2), 2.0)),
    ]
    architectures = SimpleNamespace(cache_pairs=lambda value: value)
    metadata, references = module.cache_snapshot(
        cache, architectures, torch, retain=True
    )
    assert [(row["layer"], row["kind"]) for row in metadata["components"]] == [
        (0, "key"),
        (0, "value"),
        (1, "key"),
        (1, "value"),
    ]
    assert len(references) == 4
    comparison = module.compare_cache(references, cache, architectures, torch)
    assert comparison["all_exact"] is True
    cache[1][1][0, 0, 0, 0] = 3.0
    comparison = module.compare_cache(references, cache, architectures, torch)
    assert comparison["all_exact"] is False
    assert comparison["components"][-1]["element_mismatch_count"] == 1


def test_reference_budget_is_actual_bytes_and_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load("alpha_zero_budget")
    import torch

    references = {"one": torch.zeros(4, dtype=torch.float32), "two": [torch.ones(2)]}
    assert module.reference_bytes(references) == 24
    monkeypatch.setattr(module, "REFERENCE_LIMIT_BYTES", 24)
    with pytest.raises(module.DiagnosticPhaseError, match="budget"):
        module.reference_bytes(references)


def test_resource_evidence_binds_order_owners_and_caps() -> None:
    module = load("alpha_zero_resources")
    pid = 1234
    config = {
        "cuda": {
            "gpu_uuid": "GPU-fixed",
            "protected_pid": 68068,
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
        }
    }
    rows = [
        {
            "stage": stage,
            "gpu": {"uuid": "GPU-fixed", "free_bytes": 1, "total_bytes": 2},
            "host_memory": {"available_bytes": 1, "process_rss_bytes": 1},
            "processes": [
                {"pid": 68068, "used_bytes": 2},
                {"pid": pid, "used_bytes": 3},
            ],
            "own_bytes": 3,
            "free_disk_bytes": 1,
            "unix": 1.0,
            "allocated_bytes": 1,
            "reserved_bytes": 2,
            "peak_allocated_bytes": 2,
            "peak_reserved_bytes": 3,
        }
        for stage in module.RESOURCE_STAGES
    ]
    module.validate_resource_evidence(rows, config, pid)
    bad = json.loads(json.dumps(rows))
    bad[0]["processes"].append({"pid": pid, "used_bytes": 3})
    with pytest.raises(module.DiagnosticPhaseError, match="resource"):
        module.validate_resource_evidence(bad, config, pid)
    bad = json.loads(json.dumps(rows))
    bad[1]["peak_reserved_bytes"] = (44 << 30) + 1
    with pytest.raises(module.DiagnosticPhaseError, match="resource"):
        module.validate_resource_evidence(bad, config, pid)


def test_legacy_comparison_uses_historical_digest_semantics() -> None:
    module = load("alpha_zero_legacy")
    preserved = module.preserved_control(json.loads(FAILURE.read_text()))
    old = preserved["first_pass"]
    fresh = {
        "boundaries": {
            name: {"legacy_digest": old["identity_digests"][name]}
            for name in module.FORWARD_BOUNDARIES
        },
        "normal_gradients": {
            name: {"legacy_digest": old["normal_gradient_digests"][name]}
            for name in module.NORMAL_PARAMETERS
        },
    }
    comparison = module.legacy_comparison(fresh, preserved)
    assert all(row["legacy_digest_equal"] for row in comparison["boundaries"].values())
    assert all(
        row["legacy_digest_equal"] for row in comparison["normal_gradients"].values()
    )
    fresh["boundaries"]["kl"]["legacy_digest"] = "0" * 64
    assert module.legacy_comparison(fresh, preserved)["boundaries"]["kl"] == {
        "legacy_digest_equal": False
    }


def test_diagnostic_pass_rejects_mutable_source_and_training_recipient() -> None:
    module = load("alpha_zero_frozen_inputs")
    import torch

    model = SimpleNamespace(training=False, parameters=lambda: [])
    runtime = SimpleNamespace(model=model)
    rendered = {
        "prefix_ids": list(range(module.TARGET_TOKENS)),
        "continuation_ids": list(range(65)),
        "target_ids": list(range(1, 65)),
    }
    with pytest.raises(module.DiagnosticPhaseError, match="source must remain"):
        module.diagnostic_pass(
            runtime,
            object(),
            torch.ones(1, requires_grad=True),
            object(),
            rendered,
            {},
            torch,
            retain=False,
            references=None,
        )
    model.training = True
    with pytest.raises(module.DiagnosticPhaseError, match="recipient model"):
        module.diagnostic_pass(
            runtime,
            object(),
            torch.ones(1, dtype=torch.float32),
            object(),
            rendered,
            {},
            torch,
            retain=False,
            references=None,
        )


def test_config_reuses_exact_predecessor_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("alpha_zero_config")
    predecessor = tmp_path / "predecessor.json"
    predecessor_value = {
        "timeout_seconds": module.TIMEOUT,
        "inner_timeout_seconds": module.INNER_TIMEOUT,
        "cuda": {
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
        },
        "lock": {"path": "/tmp/fixed.lock", "device": 64769, "inode": 30718008},
    }
    predecessor.write_text(json.dumps(predecessor_value))
    launcher = tmp_path / "launcher.py"
    collector = tmp_path / "collector.py"
    launcher.write_text("pass\n")
    collector.write_text("pass\n")
    fake_inputs = {
        "probes": [
            {
                "arm": "contemporaneous_primary_pure_kl",
                "case_id": module.CASE_ID,
                "training_step": module.TRAINING_STEP,
                "olmo2_prefix_tokens": module.SOURCE_TOKENS,
                "granite_prefix_tokens": module.TARGET_TOKENS,
            }
        ]
    }
    fake_base = SimpleNamespace(validate_config=lambda *_args: fake_inputs)
    monkeypatch.setattr(module, "load_module", lambda *_args: fake_base)
    plan_binding = binding(module, HERE / "PLAN.md")
    failure_binding = binding(module, FAILURE)
    approval_path = tmp_path / "approval.json"
    approval_path.write_text(
        json.dumps(
            {
                "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-plan-review/v1",
                "verdict": "APPROVE_FIXED_ALPHA_ZERO_DIAGNOSTIC_PLAN",
                "approved": True,
                "scope": "prospective fixed diagnostic only; independent local_probe_review approval; no GPU launch or code acceptance",
                "plan": plan_binding,
                "identity_failure_evidence": failure_binding,
                **module.FLAGS,
            },
            sort_keys=True,
        )
    )
    config = {
        "schema": module.CONFIG_SCHEMA,
        "worker_id": "h100",
        "seed": module.SEED,
        "predecessor_config": binding(module, predecessor),
        "identity_failure_evidence": failure_binding,
        "cleanup_failure_evidence": binding(
            module, STUDY / "alpha-zero-diagnostic-v1/cleanup-failure-evidence-v1.json"
        ),
        "cleanup_amendment": binding(module, HERE / "CLEANUP-AMENDMENT.md"),
        "plan": plan_binding,
        "plan_approval": binding(module, approval_path),
        "helpers": {
            "feasibility_base": binding(module, HERE / "diagnostic_phase.py"),
            "exact_zero_gate": binding(module, HERE / "exact_zero_gate.py"),
        },
        **lineage_config(module),
        "code": {
            "driver": binding(module, HERE / "diagnostic_phase.py"),
            "launcher": binding(module, launcher),
            "collector": binding(module, collector),
        },
        "cuda": predecessor_value["cuda"],
        "lock": predecessor_value["lock"],
        "output_root": "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/alpha-zero-bit-preserving-v1/attempt-v1",
        "timeout_seconds": module.TIMEOUT,
        "inner_timeout_seconds": module.INNER_TIMEOUT,
        "flags": module.FLAGS,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config, sort_keys=True))
    observed = module.validate_config(config, path, module.sha256(path))
    assert observed["probe"]["case_id"] == module.CASE_ID
    changed = json.loads(json.dumps(config))
    changed["timeout_seconds"] = 901
    path.write_text(json.dumps(changed, sort_keys=True))
    with pytest.raises(module.DiagnosticPhaseError, match="fixed diagnostic"):
        module.validate_config(changed, path, module.sha256(path))


def test_producer_has_no_optimizer_clip_or_endpoint_write_calls() -> None:
    tree = ast.parse((HERE / "diagnostic_phase.py").read_text())
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "step" not in calls
    assert "clip_grad_norm_" not in calls
    assert "build_optimizer" not in calls
    assert "save_endpoint" not in calls
    source = (HERE / "diagnostic_phase.py").read_text()
    for required in (
        "_validate_execution_domain",
        "accepted initializer checkpoint stat changed",
        "initializer checkpoint changed during diagnostic",
        "parameter_versions_unchanged",
        "inner diagnostic timeout exceeded",
        'args.output / "FAILED.json"',
    ):
        assert required in source


def test_cpu_receipt_explicitly_proves_no_tensor_or_gpu_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("alpha_zero_cpu_receipt")
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(module, "validate_config", lambda *_args: {})
    receipt = module.validate_only(config, "a" * 64)
    assert receipt["tensor_values_loaded"] == 0
    assert receipt["gpu_started"] is False
    assert receipt["cuda_initialized"] is False
    assert receipt["forward_backward_passes"] == 2
    assert receipt["optimizer_steps"] == 0
    assert all(receipt[key] is False for key in module.FLAGS)


def test_preserved_producer_reproduces_missing_cleanup_parent_with_real_writer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = STUDY / "alpha-zero-diagnostic-v1/diagnostic_phase.py"
    spec = importlib.util.spec_from_file_location("preserved_alpha_zero_producer", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(FileNotFoundError, match="cleanups/control.json"):
        execute_fixture(module, monkeypatch, tmp_path)
    assert (tmp_path / "attempt-v1/run-v1/arms/control.json").is_file()
    assert not (tmp_path / "attempt-v1/run-v1/cleanups").exists()
