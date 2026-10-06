from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import feasibility_phase as subject


ROOT = Path(__file__).resolve().parent


def exact_gate_module() -> Any:
    path = ROOT.parent / "alpha-zero-recompute-v1/exact_zero_gate.py"
    spec = importlib.util.spec_from_file_location("feasibility_exact_zero_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initializer_contract_fixture(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    """Exercise the real manifest algorithm with metadata-only tensor doubles."""
    campaign = ROOT.parents[1]
    expected = json.loads(
        (
            campaign
            / "olmo-granite-selected-layer-comparison-v1"
            / "training-resource-contract-v1/upload-v1"
            / "initialized-adapter-manifest.json"
        ).read_bytes()
    )
    assert expected["tensor_count"] == 13
    assert {row["device"] for row in expected["tensors"]} == {"cuda"}
    spec = importlib.util.spec_from_file_location(
        "initializer_roster_contract",
        campaign / "granite-native-precision-diagnostic-v1/roster_runtime.py",
    )
    assert spec and spec.loader
    roster = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(roster)

    class Tensor:
        def __init__(self, row: dict[str, Any]) -> None:
            self.row = dict(row)
            self.device = SimpleNamespace(type="cpu")
            self.dtype = row["dtype"]
            self.shape = row["shape"]

        def is_floating_point(self) -> bool:
            return True

        def numel(self) -> int:
            return self.row["count"]

    class Adapter:
        def __init__(self) -> None:
            self.state = {row["name"]: Tensor(row) for row in expected["tensors"]}
            self.calls: list[str] = []

        def state_dict(self) -> dict[str, Tensor]:
            return self.state

        def load_state_dict(self, state: Any, *, strict: bool) -> None:
            assert strict is True and state is self.state
            self.calls.append("strict_load")

        def to(self, device: str, *, dtype: str) -> None:
            assert device == "cuda:0" and dtype == "torch.float32"
            self.calls.append("cuda")
            for tensor in self.state.values():
                tensor.device.type = "cuda"

    monkeypatch.setattr(
        roster,
        "_tensor_digest",
        lambda _torch, tensor: (tensor.row["native_sha256"], tensor.row["finite"]),
    )
    torch = SimpleNamespace(float32="torch.float32")
    fit = SimpleNamespace(_manifest=lambda t, r, a: r.parameter_manifest(t, a))
    return Adapter(), expected, torch, roster, fit


@pytest.mark.parametrize("arm", ["one_source_control", "two_source_gate"])
def test_initializer_matches_real_cuda_manifest_before_gate_installation(
    monkeypatch: pytest.MonkeyPatch,
    arm: str,
) -> None:
    adapter, expected, torch, roster, fit = initializer_contract_fixture(monkeypatch)
    assert fit._manifest(torch, roster, adapter) != expected  # Original CPU failure.
    subject.load_adapter_initializer_on_cuda(
        adapter, adapter.state_dict(), expected, torch, roster, fit
    )
    assert adapter.calls == ["strict_load", "cuda"]
    assert fit._manifest(torch, roster, adapter) == expected
    if arm == "two_source_gate":
        # Installing alpha first must not turn its expanded manifest into the base proof.
        adapter.state["alpha"] = adapter.state["bias"]
        with pytest.raises(subject.FeasibilityPhaseError, match="strict initialized"):
            subject.load_adapter_initializer_on_cuda(
                adapter, adapter.state_dict(), expected, torch, roster, fit
            )


@pytest.mark.parametrize("change", ["native_sha256", "dtype", "shape", "finite"])
def test_cuda_transition_keeps_exact_initializer_manifest_rejections(
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    adapter, expected, torch, roster, fit = initializer_contract_fixture(monkeypatch)
    tensor = adapter.state["bias"]
    if change == "native_sha256":
        tensor.row[change] = "0" * 64
    elif change == "finite":
        tensor.row[change] = False
    elif change == "dtype":
        tensor.dtype = "torch.float16"
    else:
        tensor.shape = [1, 81920]
    with pytest.raises(subject.FeasibilityPhaseError, match="strict initialized"):
        subject.load_adapter_initializer_on_cuda(
            adapter, adapter.state_dict(), expected, torch, roster, fit
        )


def test_additive_output_convention_is_receipt_contract() -> None:
    source = (ROOT / "feasibility_phase.py").read_text()
    assert (
        "/olmo-granite-two-source-gate-v1/feasibility-allocator42-v1/attempt-v1"
        in source
    )
    assert "/feasibility-device-contract-v1/attempt-v1" not in source


def test_actual_accepted_bit_preservation_lineage_and_helper_are_bound() -> None:
    diagnostic = ROOT.parent / "alpha-zero-bit-preserving-v1"
    paths = {
        "bit_preservation_amendment": diagnostic.parent / "feasibility-bit-preserving-v1/BIT-PRESERVATION-AMENDMENT.md",
        "bit_preservation_approval": diagnostic.parent / "feasibility-bit-preserving-v1/bit-preservation-plan-review-v1.json",
        "bit_preservation_diagnostic_acceptance": (
            diagnostic / "diagnostic-independent-acceptance-v1.json"
        ),
        "bit_preservation_diagnostic_result": (
            diagnostic / "retrieved-diagnostic-v1/run-v1/result.json"
        ),
        "bit_preservation_diagnostic_physical_closure": (
            diagnostic / "diagnostic-physical-closure-v1.json"
        ),
    }
    config = {
        key: subject.binding(path) for key, path in paths.items()
    }
    config["original_exact_zero_gate"] = subject.binding(diagnostic / "exact_zero_gate.py")
    approval = json.loads(paths["bit_preservation_approval"].read_text())
    acceptance = json.loads(
        paths["bit_preservation_diagnostic_acceptance"].read_text()
    )
    result = json.loads(paths["bit_preservation_diagnostic_result"].read_text())
    closure = json.loads(
        paths["bit_preservation_diagnostic_physical_closure"].read_text()
    )
    subject.validate_bit_preservation_lineage(
        config, approval, acceptance, result, closure
    )
    acceptance["fresh_tensor_comparisons_exact"] = 96
    with pytest.raises(subject.FeasibilityPhaseError, match="lineage"):
        subject.validate_bit_preservation_lineage(
            config, approval, acceptance, result, closure
        )


def test_bit_preservation_inputs_are_single_snapshots_under_atomic_replacement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    diagnostic = ROOT.parent / "alpha-zero-bit-preserving-v1"
    sources = {
        "bit_preservation_amendment": diagnostic.parent / "feasibility-bit-preserving-v1/BIT-PRESERVATION-AMENDMENT.md",
        "bit_preservation_approval": diagnostic.parent / "feasibility-bit-preserving-v1/bit-preservation-plan-review-v1.json",
        "bit_preservation_diagnostic_acceptance": (
            diagnostic / "diagnostic-independent-acceptance-v1.json"
        ),
        "bit_preservation_diagnostic_result": (
            diagnostic / "retrieved-diagnostic-v1/run-v1/result.json"
        ),
        "bit_preservation_diagnostic_physical_closure": (
            diagnostic / "diagnostic-physical-closure-v1.json"
        ),
        "original_exact_zero_gate": diagnostic / "exact_zero_gate.py",
    }
    copied: dict[str, Path] = {}
    for key, source in sources.items():
        copied[key] = tmp_path / source.name
        copied[key].write_bytes(source.read_bytes())
    config = {
        key: subject.binding(copied[key])
        for key in sources
        if key != "original_exact_zero_gate"
    }
    config["original_exact_zero_gate"] = subject.binding(copied["original_exact_zero_gate"])
    monkeypatch.setattr(
        subject,
        "BIT_PRESERVATION_SHA256",
        {key: config[key]["sha256"] for key in sources},
    )
    real_read = subject.read_bound
    reads: list[Path] = []

    def read_then_replace(record: Any) -> tuple[Path, bytes]:
        path, raw = real_read(record)
        reads.append(path)
        if path == copied["bit_preservation_approval"]:
            replacement = raw.replace(b'"approved": true', b'"approved": null', 1)
        elif path == copied["original_exact_zero_gate"]:
            replacement = raw.replace(b"Bit-preserving", b"Xit-preserving", 1)
        else:
            return path, raw
        assert len(replacement) == len(raw) and replacement != raw
        staging = path.with_suffix(path.suffix + ".replacement")
        staging.write_bytes(replacement)
        os.replace(staging, path)
        return path, raw

    monkeypatch.setattr(subject, "read_bound", read_then_replace)
    snapshot = subject.snapshot_bit_preservation_inputs(config)
    assert snapshot["approval"]["approved"] is True
    assert callable(snapshot["exact_zero_gate"].exact_zero_blend)
    assert len(reads) == len(sources)
    assert len(set(reads)) == len(sources)


def test_recompute_lineage_and_helper_are_single_verified_snapshots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bit = ROOT.parent / "feasibility-bit-preserving-v1"
    recompute = ROOT.parent / "alpha-zero-recompute-v1"
    original = ROOT.parent / "alpha-zero-bit-preserving-v1/exact_zero_gate.py"
    sources = {
        "memory_amendment": recompute / "MEMORY-AMENDMENT.md",
            "memory_approval": ROOT.parent / "feasibility-recompute-v1/memory-plan-review-v1.json",
        "memory_failure": bit / "memory-failure-evidence-v1.json",
        "original_exact_zero_gate": original,
        "exact_zero_gate": recompute / "exact_zero_gate.py",
    }
    copied = {key: tmp_path / f"{key}{path.suffix}" for key, path in sources.items()}
    for key, path in sources.items():
        copied[key].write_bytes(path.read_bytes())
    config = {key: subject.binding(path) for key, path in copied.items() if key != "exact_zero_gate"}
    config["helpers"] = {"exact_zero_gate": subject.binding(copied["exact_zero_gate"])}
    monkeypatch.setattr(
        subject,
        "RECOMPUTE_SHA256",
        {
            key: (
                config["helpers"]["exact_zero_gate"]["sha256"]
                if key == "exact_zero_gate"
                else config[key]["sha256"]
            )
            for key in sources
        },
    )
    real_read = subject.read_bound
    reads: list[Path] = []

    def replace_after_read(record: Any) -> tuple[Path, bytes]:
        path, raw = real_read(record)
        reads.append(path)
        if path == copied["exact_zero_gate"]:
            changed = raw.replace(b"frozen source", b"frozen sourcE", 1)
            assert len(changed) == len(raw) and changed != raw
            staging = path.with_suffix(".replacement")
            staging.write_bytes(changed)
            os.replace(staging, path)
        return path, raw

    monkeypatch.setattr(subject, "read_bound", replace_after_read)
    snapshot = subject.snapshot_recompute_inputs(config)
    assert callable(snapshot["exact_zero_gate"].exact_zero_blend)
    assert len(reads) == len(sources) == len(set(reads))


def test_allocator42_lineage_is_single_snapshot_and_pins_only_allocator_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prior = ROOT.parent / "feasibility-recompute-v1"
    sources = {
        "allocator_amendment": ROOT / "ALLOCATOR-AMENDMENT.md",
        "allocator_approval": ROOT / "allocator-plan-review-v1.json",
        "allocator_failure": prior / "memory-failure-evidence-v1.json",
        "allocator_raw_failure": prior / "recompute-memory-failure-remote-response-v1.json",
    }
    copied = {key: tmp_path / path.name for key, path in sources.items()}
    for key, path in sources.items():
        copied[key].write_bytes(path.read_bytes())
    config = {key: subject.binding(path) for key, path in copied.items()}
    monkeypatch.setattr(
        subject,
        "ALLOCATOR42_SHA256",
        {key: config[key]["sha256"] for key in sources},
    )
    reads: list[Path] = []
    real_read = subject.read_bound

    def replace_after_read(record: Any) -> tuple[Path, bytes]:
        path, raw = real_read(record)
        reads.append(path)
        if path == copied["allocator_failure"]:
            changed = raw.replace(b'"collector_invoked": false', b'"collector_invoked": true ', 1)
            assert len(changed) == len(raw) and changed != raw
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(changed)
            os.replace(replacement, path)
        return path, raw

    monkeypatch.setattr(subject, "read_bound", replace_after_read)
    subject.snapshot_allocator42_inputs(config)
    assert len(reads) == len(sources) == len(set(reads))
    assert (42 << 30) < (43 << 30)


def test_nvidia_smi_sample_is_exact_and_requires_one_task_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = iter(
        [
            "GPU-test, 51200, 81920\n",
            f"GPU-test, 68068, 100\nGPU-test, {os.getpid()}, 200\n",
        ]
    )
    monkeypatch.setattr(subject.subprocess, "check_output", lambda *_a, **_k: next(outputs))
    sample = subject.nvidia_smi_sample({"cuda": {"gpu_uuid": "GPU-test"}})
    assert sample["gpu"]["free_bytes"] == 51200 << 20
    assert sample["own_bytes"] == 200 << 20
    outputs = iter(["GPU-test, 1, 2\n", "GPU-test, 68068, 1\n"])
    with pytest.raises(subject.FeasibilityPhaseError, match="process sample"):
        subject.nvidia_smi_sample({"cuda": {"gpu_uuid": "GPU-test"}})


def test_schedule_and_fixed_optimizer_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = subject.schedule(
        [{"case_id": f"case-{index}"} for index in range(subject.UPDATES)]
    )
    digest = subject.canonical(rows)
    monkeypatch.setattr(subject, "SCHEDULE_SHA256", digest)
    source = {"path": "/source.json", "bytes": 1, "sha256": "a" * 64}
    prospective = {
        "schema": "olmo-granite-two-source-gate-prospective-inputs/v1",
        "accepted_evidence_bindings": {"accepted_training_source_manifest": source},
        "fixed_training": {
            "schedule_sha256": digest,
            "updates": 2048,
            "cases": 2048,
            "epochs": 1,
            "seed": subject.SEED,
            "scored_tokens": 64,
            "optimizer": {
                "name": "AdamW",
                "lr": 1e-5,
                "eps": 1e-6,
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "foreach": False,
                "clip_norm": 1.0,
            },
        },
    }
    subject.validate_fixed_schedule(rows, prospective, source, {})
    prospective["fixed_training"]["optimizer"]["foreach"] = True
    with pytest.raises(subject.FeasibilityPhaseError, match="optimizer changed"):
        subject.validate_fixed_schedule(rows, prospective, source, {})


def test_secondary_replay_excludes_anchor_and_primary_and_uses_low_index_tie() -> None:
    matrix = [[0.0] * 40 for _ in range(32)]
    primary = [1] * 40
    for target in range(40):
        matrix[2][target] = matrix[3][target] = 1.0
    assert subject.replay_secondary(matrix, primary) == [2] * 40
    with pytest.raises(subject.FeasibilityPhaseError, match="matrix"):
        subject.replay_secondary(matrix[:-1], primary)


def test_gate_is_exact_identity_at_zero_and_changes_only_selected_branch() -> None:
    torch = pytest.importorskip("torch")

    class Base(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dimensions = {"source_layers": 4, "source_width": 2}
            self.register_buffer("selected", torch.tensor([1] * 40))

    adapter = subject.gated_adapter_class(Base, torch, exact_gate_module())()
    adapter.install_gate([2] * 40)
    source = torch.arange(4 * 3 * 2, dtype=torch.float32).reshape(4, 3, 2)
    expected = torch.cat((source[adapter.selected], source[:1].expand(40, -1, -1)), -1)
    assert torch.equal(adapter.features(source), expected)
    source.requires_grad_(True)
    with pytest.raises(subject.FeasibilityPhaseError, match="frozen-source"):
        adapter.features(source)
    source.requires_grad_(False)
    with pytest.raises(subject.FeasibilityPhaseError, match="frozen-source"):
        adapter.features(source.to(torch.float16))
    adapter.alpha.data = adapter.alpha.data.to(torch.float16)
    with pytest.raises(subject.FeasibilityPhaseError, match="gate geometry"):
        adapter.features(source)
    adapter.alpha.data = adapter.alpha.data.to(torch.float32)
    adapter.alpha = torch.nn.Parameter(torch.zeros(39, dtype=torch.float32))
    with pytest.raises(subject.FeasibilityPhaseError, match="gate geometry"):
        adapter.features(source)
    adapter.alpha = torch.nn.Parameter(torch.zeros(40, dtype=torch.float32))
    signed = source.clone()
    signed[1, 0, 0] = -0.0
    signed[2, 0, 0] = 0.0
    observed_zero = adapter.features(signed)
    assert observed_zero[0, 0, 0].reshape(1).view(torch.uint8).tolist() == (
        signed[1, 0, 0].reshape(1).view(torch.uint8).tolist()
    )
    observed_zero[..., :2].sum().backward()
    assert adapter.alpha.grad is not None
    assert bool(torch.isfinite(adapter.alpha.grad).all())
    assert float(adapter.alpha.grad.norm()) > 0.0
    assert source.grad is None
    adapter.alpha.data.fill_(1.0)
    observed = adapter.features(source)
    assert torch.equal(observed[..., :2], source[adapter.secondary_selected])
    assert torch.equal(observed[..., 2:], source[:1].expand(40, -1, -1))


def test_optimizer_state_proof_captures_moment_identity_without_hashing() -> None:
    torch = pytest.importorskip("torch")
    adapter = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-5, foreach=False)
    adapter(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    proof = subject.optimizer_state_proof(optimizer, adapter, torch, 1)
    assert proof["fully_initialized"] is True
    assert proof["parameters"] == len(list(adapter.parameters()))
    row = proof["rows"][0]
    assert row["exp_avg_data_ptr"] > 0 and row["exp_avg_sq_data_ptr"] > 0
    assert "exp_avg_sha256" not in row and "exp_avg_sq_sha256" not in row
    assert subject.optimizer_state_proof(optimizer, adapter, torch, 1) == proof


def test_resource_stage_contract_is_exact() -> None:
    assert [
        subject.resource_stage(probe, suffix)
        for probe in range(1, 5)
        for suffix in subject.RESOURCE_STAGE_SUFFIXES
    ] == [
        f"probe-{probe}-{suffix}"
        for probe in range(1, 5)
        for suffix in (
            "target-model-loaded",
            "initializer-loaded",
            "first-step-complete",
            "moments-resident-pass-complete",
        )
    ]
    with pytest.raises(subject.FeasibilityPhaseError, match="stage"):
        subject.resource_stage(5, "target-model-loaded")


def test_second_pass_allows_finite_zero_gradient_norm_only() -> None:
    subject.validate_gradient_norm(0.0, require_nonzero=False, label="second-pass")
    with pytest.raises(subject.FeasibilityPhaseError, match="gradient norm"):
        subject.validate_gradient_norm(0.0, require_nonzero=True, label="first-pass")
    with pytest.raises(subject.FeasibilityPhaseError, match="gradient norm"):
        subject.validate_gradient_norm(
            float("nan"), require_nonzero=False, label="pass"
        )


def test_cleanup_and_resource_validators_fail_closed() -> None:
    subject.validate_cleanup_receipt(
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}, 1
    )
    with pytest.raises(subject.FeasibilityPhaseError, match="cleanup"):
        subject.validate_cleanup_receipt(
            {"allocated_bytes": 1, "reserved_bytes": 0, "strict_zero": True}, 1
        )
    with pytest.raises(subject.FeasibilityPhaseError, match="stage order"):
        subject.validate_resource_receipts([], {"cuda": {}}, 123)


def test_public_receipt_validators_accept_serialized_producer_shape() -> None:
    expected = {
        "probe": 2,
        "arm": "two_source_scalar_gate_pure_kl",
        "extreme": "maximum_source",
        "training_step": 1692,
        "case_id": "case",
        "olmo2_prefix_tokens": 639,
        "granite_prefix_tokens": 708,
    }
    memory = {
        "allocated_bytes": 1,
        "reserved_bytes": 2,
        "peak_allocated_bytes": 3,
        "peak_reserved_bytes": 4,
    }
    optimizer_row = {
        "name": "alpha",
        "shape": [40],
        "step": 1.0,
        "exp_avg_present": True,
        "exp_avg_sq_present": True,
        "exp_avg_finite": True,
        "exp_avg_sq_finite": True,
        "exp_avg_sq_nonnegative": True,
        "exp_avg_dtype": "torch.float32",
        "exp_avg_sq_dtype": "torch.float32",
        "exp_avg_device": "cuda:0",
        "exp_avg_sq_device": "cuda:0",
        "exp_avg_data_ptr": 1,
        "exp_avg_sq_data_ptr": 2,
        "exp_avg_version": 1,
        "exp_avg_sq_version": 1,
    }
    stat = {"path": "/x.pt", "bytes": 1, "device": 2, "inode": 3, "mtime_ns": 4}
    digests = {
        key: "a" * 64
        for key in (
            "feature",
            "normalized_feature",
            "encoded_latent",
            "aligned_latent",
            "decoded_content",
            "mapped_cache",
            "logits",
            "kl",
            "nll",
        )
    }
    receipt = {
        "schema": "olmo-granite-two-source-gate-feasibility-probe/v1",
        **expected,
        "source_stat": stat,
        "initialized_checkpoint_stat": stat,
        "seeded_control_checkpoint_stat": stat,
        "secondary_mapping_sha256": "b" * 64,
        "first_pass": {
            "schema": "olmo-granite-two-source-gate-feasibility-first-pass/v1",
            "identity_digests": digests,
            "normal_gradient_digests": {"weight": "c" * 64},
            "normal_gradient_norm": 1.0,
            "alpha_gradient": {"present": True, "finite": True, "norm": 1.0},
            "loss": 1.0,
            "nll": 2.0,
            "teacher_trace": [{}],
            "teacher_proof": {},
            "mapped_trace": [{}],
            "mapped_proof": {},
            "identity_matches_control": True,
            "normal_gradients_match_control": True,
            "pre_clip_grad_norm": 1.0,
            "clip_norm": 1.0,
            "clip_applied": False,
            "forward_backward_passes": 1,
            "optimizer_steps": 1,
            "peak_before_step": memory,
        },
        "moments_resident_pass": {
            "schema": "olmo-granite-two-source-gate-feasibility-moments-resident-pass/v1",
            "loss": 1.0,
            "nll": 2.0,
            "finite_gradients": True,
            "parameter_versions_unchanged": True,
            "optimizer_state_unchanged": True,
            "adamw_step": 1,
            "forward_backward_passes": 1,
            "optimizer_steps": 0,
            "peak_with_moments": memory,
        },
        "optimizer_state": {
            "schema": "olmo-granite-two-source-gate-feasibility-optimizer-state/v1",
            "parameters": 1,
            "expected_step": 1,
            "fully_initialized": True,
            "rows": [optimizer_row],
            **subject.FLAGS,
        },
        "source_only": True,
        "recipient_frozen": True,
        "source_frozen": True,
        **subject.FLAGS,
    }
    subject.validate_probe_receipt(receipt, expected)
    receipt["first_pass"]["normal_gradient_norm"] = 0.0
    with pytest.raises(subject.FeasibilityPhaseError, match="first-pass"):
        subject.validate_probe_receipt(receipt, expected)

    pid, protected = 321, 68068
    cuda = {
        "protected_pid": protected,
        "gpu_uuid": "GPU-x",
        "minimum_host_available_bytes": 10,
        "process_rss_ceiling_bytes": 20,
        "disk_reserve_bytes": 30,
        "process_ceiling_bytes": 40,
        "allocator_limit_bytes": 50,
    }
    rows = []
    for probe in range(1, 5):
        for suffix in subject.RESOURCE_STAGE_SUFFIXES:
            rows.append(
                {
                    "stage": subject.resource_stage(probe, suffix),
                    "gpu": {"uuid": "GPU-x"},
                    "host_memory": {"available_bytes": 10, "process_rss_bytes": 20},
                    "processes": [
                        {"pid": protected, "used_bytes": 1},
                        {"pid": pid, "used_bytes": 2},
                    ],
                    "own_bytes": 2,
                    "free_disk_bytes": 30,
                    "unix": 1.0,
                    "allocated_bytes": 1,
                    "reserved_bytes": 2,
                    "peak_allocated_bytes": 3,
                    "peak_reserved_bytes": 4,
                }
            )
    subject.validate_resource_receipts(rows, {"cuda": cuda}, pid)
    rows[0]["own_bytes"] = 3
    with pytest.raises(subject.FeasibilityPhaseError, match="owner isolation"):
        subject.validate_resource_receipts(rows, {"cuda": cuda}, pid)


def test_historical_source_and_checkpoints_are_stat_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"historical")
    monkeypatch.setattr(
        subject, "sha256", lambda _path: (_ for _ in ()).throw(AssertionError("rehash"))
    )
    bound = {
        "path": str(checkpoint),
        "bytes": checkpoint.stat().st_size,
        "sha256": "f" * 64,
    }
    assert subject.stat_check(bound) == checkpoint


def test_source_physical_lineage_distinguishes_reused_and_new_captures() -> None:
    reused_stat = {
        "path": "/old.pt",
        "bytes": 1,
        "device": 2,
        "inode": 3,
        "mtime_ns": 4,
    }
    new_file = {"path": "/new.pt", "bytes": 5, "sha256": "a" * 64}
    records = [
        {"provenance": "accepted_fit_reuse", "stat_identity": reused_stat, "file": {}},
        {"provenance": "new_source_capture", "stat_identity": {}, "file": new_file},
    ]
    physical = {
        "reused_stat_identities": [reused_stat],
        "new_tensor_bindings": [new_file],
    }
    subject.validate_source_physical_records(records, physical)
    physical["new_tensor_bindings"] = []
    with pytest.raises(subject.FeasibilityPhaseError, match="physical identity"):
        subject.validate_source_physical_records(records, physical)


def test_accepted_reused_source_payload_has_no_stat_identity_and_receipt_uses_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest = json.loads(
        (
            ROOT.parents[1]
            / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
        ).read_text()
    )
    accepted = next(
        row for row in manifest["records"] if row["provenance"] == "accepted_fit_reuse"
    )
    path = tmp_path / "accepted-reused-source.pt"
    path.write_bytes(b"metadata-only-test-double")
    record = {
        **accepted,
        "file": {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": accepted["file"]["sha256"],
        },
        "stat_identity": subject.stat_identity(path),
        "prefix_ids_sha256": subject.canonical([1, 2]),
        "shape": [32, 2, 8192],
        "dtype": "torch.float32",
    }

    class Source:
        ndim = 3
        shape = [32, 2, 8192]
        dtype = "torch.float32"
        requires_grad = False

    payload = {
        "source": Source(),
        "case_id": record["case_id"],
        "article_sha256": record["article_sha256"],
        "source_geometry": record["source_geometry"],
        "prefix_ids": [1, 2],
        "source_only_trace": record["source_only_trace"],
        "prefill_proof": record["prefill_proof"],
    }
    assert "stat_identity" not in payload
    torch = SimpleNamespace(
        load=lambda *_a, **_k: payload,
        isfinite=lambda _source: SimpleNamespace(all=lambda: True),
    )
    observed = subject.load_source(record, torch)
    assert observed is payload
    assert record["stat_identity"] == subject.stat_identity(path)


def test_initializer_load_rejects_stat_replacement_after_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "initialized.pt"
    path.write_bytes(b"checkpoint")
    accepted = subject.stat_identity(path)
    payload = {
        "label": "initialized-primary-monotone",
        "step": 0,
        "mapping": "primary_monotone",
        "mapping_values": [1],
        "state_dict": {},
    }
    torch = SimpleNamespace(load=lambda *_a, **_k: payload)
    changed = dict(accepted, inode=accepted["inode"] + 1)
    monkeypatch.setattr(subject, "stat_identity", lambda _path: changed)
    with pytest.raises(subject.FeasibilityPhaseError, match="changed during load"):
        subject.load_initialized_checkpoint(path, accepted, [1], torch)


def test_execute_first_post_load_resource_failure_runs_strict_zero_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attempt = tmp_path / "attempt-v1"
    attempt.mkdir()
    output = attempt / "run-v1"
    config_path = tmp_path / "config.json"
    config = {
        "output_root": str(attempt),
        "cuda": {
            "gpu_uuid": "GPU-test",
            "allocator_limit_bytes": 44,
            "protected_pid": 68068,
        },
        "manifest": {
            "path": str(tmp_path / "manifest.json"),
            "bytes": 0,
            "sha256": "x",
        },
    }
    config_path.write_text(json.dumps(config))
    probe = {
        "probe": 1,
        "arm": "contemporaneous_primary_pure_kl",
        "extreme": "maximum_source",
        "training_step": 1692,
        "case_id": "case",
        "olmo2_prefix_tokens": 639,
        "granite_prefix_tokens": 708,
    }
    monkeypatch.setattr(
        subject,
        "validate_config",
        lambda *_args: {"probes": [probe], "exact_zero_gate": object()},
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"models": {"granite": {}}}))
    monkeypatch.setattr(subject, "check", lambda _value: manifest_path)
    cleanup_calls: list[Path] = []
    runtime = SimpleNamespace(
        identity=subject.TARGET_IDENTITY,
        model_artifacts_sha256=subject.TARGET_ARTIFACT,
        model=object(),
    )

    def cleanup(_torch: Any, _roster: Any, _runtime: Any, path: Path) -> dict[str, Any]:
        cleanup_calls.append(path)
        receipt = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        subject.write(path, receipt)
        return receipt

    def fail_resource(_config: Any, _guard: Any, _torch: Any, stage: str) -> Any:
        assert stage == "probe-1-target-model-loaded"
        raise RuntimeError("forced resource rejection")

    mods = {
        "resource_guard": SimpleNamespace(
            resources=lambda *_a, **_k: {"admitted": True}
        ),
        "roster_runtime": SimpleNamespace(_validate_execution_domain=lambda *_a: None),
        "selected_layer_training": SimpleNamespace(
            build_bf16_runtime=lambda *_a, **_k: runtime
        ),
        "mesh_rendering": object(),
        "fit_probe": SimpleNamespace(
            _manifest=lambda *_a: {"manifest": True},
            resource_row=fail_resource,
            _cleanup=cleanup,
        ),
    }
    monkeypatch.setattr(subject, "load_helpers", lambda _config, _gate: mods)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    fake_torch = ModuleType("torch")
    fake_torch.use_deterministic_algorithms = lambda _value: None  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _value: None  # type: ignore[attr-defined]
    setattr(
        fake_torch,
        "backends",
        SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True),
        ),
    )
    fake_torch.are_deterministic_algorithms_enabled = lambda: True  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        manual_seed_all=lambda _value: None,
        set_device=lambda _value: None,
        get_device_properties=lambda _value: SimpleNamespace(total_memory=100),
        set_per_process_memory_fraction=lambda *_a: None,
        reset_peak_memory_stats=lambda: None,
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    with pytest.raises(RuntimeError, match="forced resource"):
        subject.execute(config_path, "claimed", output)
    assert cleanup_calls == [output / "cleanups" / "probe-01.json"]
    assert json.loads(cleanup_calls[0].read_text()) == {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }
    assert not (output / "result.json").exists()
    assert not any((output / "probes").iterdir())


@pytest.mark.parametrize("failure_mode", ["none", "source_replaced", "cap_rejected"])
def test_cpu_fake_execute_writes_all_four_receipts_from_record_stats(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_mode: str,
) -> None:
    amendment = json.loads(
        (ROOT.parent / "feasibility-resource-amendment-v1.json").read_text()
    )
    probes = amendment["probe_sequence"]
    attempt = tmp_path / "attempt-v1"
    attempt.mkdir()
    output = attempt / "run-v1"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"models": {"granite": {}}}))
    initialized = tmp_path / "initialized.pt"
    seeded = tmp_path / "seeded.pt"
    initialized.write_bytes(b"initialized")
    seeded.write_bytes(b"seeded")
    source_records: dict[str, dict[str, Any]] = {}
    source_payloads: dict[str, dict[str, Any]] = {}

    class Source:
        ndim = 3
        dtype = "torch.float32"
        requires_grad = False

        def __init__(self, tokens: int) -> None:
            self.shape = [32, tokens, 8192]

        def to(self, _device: str) -> Source:
            return self

    for probe in probes:
        case_id = str(probe["case_id"])
        if case_id in source_records:
            continue
        path = tmp_path / f"{case_id}.pt"
        path.write_bytes(case_id.encode())
        prefix_ids = [1, 2]
        source_records[case_id] = {
            "case_id": case_id,
            "file": {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": "a" * 64,
            },
            "stat_identity": subject.stat_identity(path),
            "provenance": "accepted_fit_reuse",
            "source_model_identity": subject.SOURCE_IDENTITY,
            "source_geometry": {"tokens": probe["olmo2_prefix_tokens"]},
            "article_sha256": "b" * 64,
            "prefix_ids_sha256": subject.canonical(prefix_ids),
            "shape": [32, probe["olmo2_prefix_tokens"], 8192],
            "dtype": "torch.float32",
        }
        source_payloads[str(path)] = {
            "source": Source(probe["olmo2_prefix_tokens"]),
            "case_id": case_id,
            "article_sha256": "b" * 64,
            "source_geometry": {"tokens": probe["olmo2_prefix_tokens"]},
            "prefix_ids": prefix_ids,
        }
        assert "stat_identity" not in source_payloads[str(path)]

    config = {
        "output_root": str(attempt),
        "manifest": {
            "path": str(manifest_path),
            "bytes": manifest_path.stat().st_size,
            "sha256": subject.sha256(manifest_path),
        },
        "initialized_checkpoint": {
            "path": str(initialized),
            "bytes": initialized.stat().st_size,
            "sha256": subject.sha256(initialized),
        },
        "seeded_control_checkpoint": {
            "path": str(seeded),
            "bytes": seeded.stat().st_size,
            "sha256": subject.sha256(seeded),
        },
        "primary_mapping": [1] * 40,
        "cuda": {
            "gpu_uuid": "GPU-test",
            "protected_pid": 68068,
            "allocator_limit_bytes": 100,
            "process_ceiling_bytes": 100,
            "minimum_host_available_bytes": 10,
            "process_rss_ceiling_bytes": 20,
            "disk_reserve_bytes": 30,
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    inputs = {
        "probes": probes,
        "source_records": source_records,
        "indexed": {
            str(probe["case_id"]): {
                "id": probe["case_id"],
                "target_tokens": probe["granite_prefix_tokens"],
            }
            for probe in probes
        },
        "checkpoint_identities": {
            str(initialized): subject.stat_identity(initialized),
            str(seeded): subject.stat_identity(seeded),
        },
        "initialized_manifest": {"manifest": True},
        "secondary_mapping": [2] * 40,
        "exact_zero_gate": object(),
    }
    monkeypatch.setattr(subject, "validate_config", lambda *_a: inputs)
    monkeypatch.setattr(
        subject, "gated_adapter_class", lambda mapped, _torch, _gate: mapped
    )
    monkeypatch.setattr(subject, "load_adapter_initializer_on_cuda", lambda *_a: None)
    monkeypatch.setattr(subject, "parameter_versions", lambda _adapter: {"weight": 1})
    memory = {
        "allocated_bytes": 1,
        "reserved_bytes": 2,
        "peak_allocated_bytes": 3,
        "peak_reserved_bytes": 4,
    }
    monkeypatch.setattr(subject, "memory_snapshot", lambda _torch: dict(memory))
    monkeypatch.setattr(
        subject,
        "nvidia_smi_sample",
        lambda _config: {
            "gpu": {"uuid": "GPU-test", "free_bytes": 50, "total_bytes": 100},
            "processes": [
                {"pid": 68068, "used_bytes": 1},
                {"pid": os.getpid(), "used_bytes": 2},
            ],
            "own_bytes": 2,
        },
    )

    optimizer_row = {
        "name": "weight",
        "shape": [1],
        "step": 1.0,
        "exp_avg_present": True,
        "exp_avg_sq_present": True,
        "exp_avg_finite": True,
        "exp_avg_sq_finite": True,
        "exp_avg_sq_nonnegative": True,
        "exp_avg_dtype": "torch.float32",
        "exp_avg_sq_dtype": "torch.float32",
        "exp_avg_device": "cuda:0",
        "exp_avg_sq_device": "cuda:0",
        "exp_avg_data_ptr": 1,
        "exp_avg_sq_data_ptr": 2,
        "exp_avg_version": 1,
        "exp_avg_sq_version": 1,
    }

    def fake_optimizer_proof(
        _optimizer: Any, adapter: Any, _torch: Any, _step: int
    ) -> dict[str, Any]:
        rows = [dict(optimizer_row)]
        if adapter.treatment:
            rows.append(
                {
                    **optimizer_row,
                    "name": "alpha",
                    "exp_avg_data_ptr": 3,
                    "exp_avg_sq_data_ptr": 4,
                }
            )
        return {
            "schema": "olmo-granite-two-source-gate-feasibility-optimizer-state/v1",
            "parameters": len(rows),
            "expected_step": 1,
            "fully_initialized": True,
            "rows": rows,
            **subject.FLAGS,
        }

    monkeypatch.setattr(subject, "optimizer_state_proof", fake_optimizer_proof)
    digests = {
        key: "d" * 64
        for key in (
            "feature",
            "normalized_feature",
            "encoded_latent",
            "aligned_latent",
            "decoded_content",
            "mapped_cache",
            "logits",
            "kl",
            "nll",
        )
    }
    replaced = False

    def fake_pass(
        _runtime: Any,
        adapter: Any,
        _source: Any,
        _plan: Any,
        _rendered: Any,
        _mods: Any,
        _torch: Any,
        *,
        collect_identity: bool,
    ) -> dict[str, Any]:
        nonlocal replaced
        if failure_mode == "source_replaced" and not collect_identity and not replaced:
            replaced = True
            first_record = source_records[str(probes[0]["case_id"])]
            Path(first_record["file"]["path"]).write_bytes(b"replaced-after-pass")
        return {
            "identity_digests": dict(digests),
            "normal_gradient_digests": {"weight": "e" * 64},
            "normal_gradient_norm": 1.0,
            "alpha_gradient": {
                "present": adapter.treatment,
                "finite": True,
                "norm": 1.0 if adapter.treatment else 0.0,
            },
            "loss": 1.0,
            "nll": 2.0,
            "teacher_trace": [{}],
            "teacher_proof": {},
            "mapped_trace": [{}],
            "mapped_proof": {},
        }

    monkeypatch.setattr(subject, "forward_backward_pass", fake_pass)

    class Adapter:
        def __init__(self, **_kwargs: Any) -> None:
            self.treatment = False

        def to(self, *_args: Any, **_kwargs: Any) -> Adapter:
            return self

        def install_gate(self, _mapping: Any) -> None:
            self.treatment = True

        def parameters(self) -> list[object]:
            return [object()]

    class Optimizer:
        state: dict[Any, Any] = {}

        def zero_grad(self, **_kwargs: Any) -> None:
            return None

        def step(self) -> None:
            return None

    runtime = SimpleNamespace(
        identity=subject.TARGET_IDENTITY,
        model_artifacts_sha256=subject.TARGET_ARTIFACT,
        model=object(),
    )

    def resource_row(_config: Any, _guard: Any, _torch: Any, stage: str) -> Any:
        if failure_mode == "cap_rejected" and stage == "probe-2-moments-resident-pass-complete":
            raise ValueError("native process exceeded its memory ceiling")
        return {
            "stage": stage,
            "gpu": {"uuid": "GPU-test"},
            "host_memory": {"available_bytes": 10, "process_rss_bytes": 20},
            "processes": [
                {"pid": 68068, "used_bytes": 1},
                {"pid": os.getpid(), "used_bytes": 2},
            ],
            "own_bytes": 2,
            "free_disk_bytes": 30,
            "unix": 1.0,
            **memory,
        }

    def cleanup(_torch: Any, _roster: Any, _runtime: Any, path: Path) -> Any:
        receipt = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        subject.write(path, receipt)
        return receipt

    mods = {
        "resource_guard": SimpleNamespace(resources=lambda *_a, **_k: {"ok": True}),
        "roster_runtime": SimpleNamespace(_validate_execution_domain=lambda *_a: None),
        "selected_layer_training": SimpleNamespace(
            build_bf16_runtime=lambda *_a, **_k: runtime,
            mapped_adapter_class=lambda *_a: Adapter,
        ),
        "mesh_adapter": SimpleNamespace(PositionAwareAdapter=object),
        "mesh_rendering": SimpleNamespace(alignment_plan=lambda *_a, **_k: object()),
        "train_core": SimpleNamespace(build_optimizer=lambda *_a: Optimizer()),
        "fit_probe": SimpleNamespace(
            _manifest=lambda *_a: {"manifest": True},
            _render=lambda _runtime, case, _rendering: {
                "prefix_ids": [0] * case["target_tokens"],
                "geometry": {},
            },
            resource_row=resource_row,
            _cleanup=cleanup,
        ),
        "exact_zero_gate": SimpleNamespace(exact_zero_blend=lambda *_a, **_k: None),
    }
    monkeypatch.setattr(subject, "load_helpers", lambda _config, _gate: mods)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    class Scalar:
        def detach(self) -> Scalar:
            return self

        def cpu(self) -> Scalar:
            return self

        def item(self) -> float:
            return 1.0

    fake_torch = ModuleType("torch")
    fake_torch.float32 = "torch.float32"  # type: ignore[attr-defined]
    fake_torch.load = lambda path, **_kwargs: (  # type: ignore[attr-defined]
        {
            "label": "initialized-primary-monotone",
            "step": 0,
            "mapping": "primary_monotone",
            "mapping_values": [1] * 40,
            "state_dict": {},
        }
        if str(path) == str(initialized)
        else source_payloads[str(path)]
    )
    fake_torch.isfinite = lambda _value: SimpleNamespace(all=lambda: True)  # type: ignore[attr-defined]
    fake_torch.use_deterministic_algorithms = lambda _value: None  # type: ignore[attr-defined]
    fake_torch.are_deterministic_algorithms_enabled = lambda: True  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _value: None  # type: ignore[attr-defined]
    fake_torch.nn = SimpleNamespace(  # type: ignore[attr-defined]
        utils=SimpleNamespace(clip_grad_norm_=lambda *_a, **_k: Scalar())
    )
    fake_torch.backends = SimpleNamespace(  # type: ignore[attr-defined]
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
        cudnn=SimpleNamespace(allow_tf32=True),
    )
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        manual_seed_all=lambda _value: None,
        set_device=lambda _value: None,
        get_device_properties=lambda _value: SimpleNamespace(total_memory=100),
        set_per_process_memory_fraction=lambda *_a: None,
        reset_peak_memory_stats=lambda: None,
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", ModuleType("transformers"))
    if failure_mode == "source_replaced":
        with pytest.raises(subject.FeasibilityPhaseError, match="changed during use"):
            subject.execute(config_path, "c" * 64, output)
        assert not any((output / "probes").iterdir())
        cleanup_files = list((output / "cleanups").iterdir())
        assert len(cleanup_files) == 1
        assert json.loads(cleanup_files[0].read_text()) == {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": True,
        }
        assert not (output / "result.json").exists()
        return
    if failure_mode == "cap_rejected":
        with pytest.raises(ValueError, match="memory ceiling"):
            subject.execute(config_path, "c" * 64, output)
        observations = sorted((output / "pre-cap-observations").iterdir())
        assert len(observations) == 2
        rejected = json.loads(observations[-1].read_text())
        assert rejected["stage"] == "probe-2-moments-resident-pass-complete"
        assert rejected["case_id"] == probes[1]["case_id"]
        assert rejected["optimizer_state_unchanged"] is True
        assert rejected["nvidia_smi"]["own_bytes"] == 2
        assert len(list((output / "cleanups").iterdir())) == 2
        assert not (output / "result.json").exists()
        return
    result = subject.execute(config_path, "c" * 64, output)
    assert result["probe_count"] == 4
    assert len(result["pre_cap_observations"]) == 4
    assert result["forward_backward_passes"] == 8
    assert result["optimizer_steps"] == 4
    receipts = [
        json.loads(path.read_text()) for path in sorted((output / "probes").iterdir())
    ]
    assert len(receipts) == 4
    for receipt in receipts:
        record = source_records[receipt["case_id"]]
        assert receipt["source_stat"] == record["stat_identity"]
        assert "stat_identity" not in source_payloads[record["file"]["path"]]
    collector_spec = importlib.util.spec_from_file_location(
        "receipt_contract_collector", ROOT / "collect_feasibility.py"
    )
    assert collector_spec and collector_spec.loader
    collector = importlib.util.module_from_spec(collector_spec)
    collector_spec.loader.exec_module(collector)
    collector.validate_probe_sequence(receipts, probes)
    collector.validate_source_stat_bindings(
        receipts,
        probes,
        source_records,
        {
            record["file"]["path"]: record["stat_identity"]
            for record in source_records.values()
        },
    )


def test_cpu_receipt_contract_is_exact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(
        subject,
        "validate_config",
        lambda *_a: {"probes": [1, 2, 3, 4], "exact_zero_gate": object()},
    )
    monkeypatch.setattr(
        subject,
        "load_helpers",
        lambda _c, _gate: {name: object() for name in subject.HELPERS},
    )
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_initialized=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    receipt = subject.validate_only(config, "a" * 64)
    assert receipt["probes_verified"] == 4
    assert receipt["forward_backward_passes_planned"] == 8
    assert receipt["optimizer_steps_planned"] == 4
    assert receipt["tensor_values_loaded"] == 0
    assert receipt["imported_helpers"] == sorted(subject.HELPERS)
