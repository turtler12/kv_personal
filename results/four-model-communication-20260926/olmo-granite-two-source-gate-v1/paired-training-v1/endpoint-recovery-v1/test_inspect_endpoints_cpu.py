import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parent


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


inspection = module(ROOT / "inspect_endpoints_cpu.py", "endpoint_cpu_inspection_tested")
roster_path = (
    ROOT.parents[2] / "layer-correspondence-audit-v1/upload-v1/roster_runtime.py"
)
assert (
    hashlib.sha256(roster_path.read_bytes()).hexdigest()
    == "37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b"
)
roster = module(roster_path, "endpoint_inspection_actual_roster")


def fixture(treatment=True):
    config = {
        "primary_mapping": [i % 32 for i in range(40)],
        "secondary_mapping": [(i + 1) % 32 for i in range(40)],
    }
    model = torch.nn.Module()
    model.register_parameter(
        "normal",
        torch.nn.Parameter(torch.arange(80, dtype=torch.float32).reshape(40, 2)),
    )
    model.register_buffer(
        "selected", torch.tensor(config["primary_mapping"], dtype=torch.int64)
    )
    if treatment:
        model.register_parameter(
            "alpha", torch.nn.Parameter(torch.arange(40, dtype=torch.float32) / 100)
        )
        model.register_buffer(
            "secondary_selected",
            torch.tensor(config["secondary_mapping"], dtype=torch.int64),
        )
    manifest = roster.parameter_manifest(torch, model)
    # The original manifest was produced on CUDA; values remain identical on CPU.
    for row in manifest["tensors"]:
        row["device"] = "cuda"
    arm = (
        "two_source_scalar_gate_pure_kl"
        if treatment
        else "contemporaneous_primary_pure_kl"
    )
    payload = {"arm": arm, "state_dict": model.state_dict()}
    metadata = {"arm": arm, "checkpoint": {}, "adapter_manifest": manifest}
    alpha = (
        inspection.canonical(payload["state_dict"]["alpha"].tolist())
        if treatment
        else None
    )
    return payload, metadata, config, alpha


def run(values):
    payload, metadata, config, alpha = values
    return inspection.inspect_state(payload, metadata, config, roster, torch, alpha)


def test_actual_frozen_roster_excludes_integer_buffers_and_inspection_proves_them():
    values = fixture()
    assert {row["name"] for row in values[1]["adapter_manifest"]["tensors"]} == {
        "normal",
        "alpha",
    }
    result = run(values)
    assert {row["name"] for row in result["integer_buffers"]} == {
        "selected",
        "secondary_selected",
    }
    assert result["alpha_update_digest_verified"] is True
    assert result["tensor_values_transported"] == 0
    assert all("values" not in row for row in result["integer_buffers"])


def test_control_has_only_primary_buffer_and_no_gate():
    result = run(fixture(False))
    assert result["complete_state_names"] == ["normal", "selected"]
    assert result["alpha_update_digest_verified"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_secondary",
        "extra_tensor",
        "wrong_secondary",
        "wrong_primary",
        "integer_dtype",
        "float_dtype",
        "wrong_shape",
        "changed_weight",
        "nan",
        "wrong_alpha",
        "scalar_metadata",
        "duplicate_manifest",
    ],
)
def test_rejects_invalid_endpoint(mutation):
    payload, metadata, config, alpha = copy.deepcopy(fixture())
    state = payload["state_dict"]
    if mutation == "missing_secondary":
        del state["secondary_selected"]
    elif mutation == "extra_tensor":
        state["extra"] = torch.ones(1)
    elif mutation == "wrong_secondary":
        state["secondary_selected"][0] = 31
    elif mutation == "wrong_primary":
        state["selected"][0] = 31
    elif mutation == "integer_dtype":
        state["selected"] = state["selected"].to(torch.int32)
    elif mutation == "float_dtype":
        state["normal"] = state["normal"].to(torch.float64)
    elif mutation == "wrong_shape":
        state["normal"] = state["normal"].reshape(2, 40)
    elif mutation == "changed_weight":
        state["normal"][0, 0] = 1
    elif mutation == "nan":
        state["normal"][0, 0] = float("nan")
    elif mutation == "wrong_alpha":
        alpha = "0" * 64
    elif mutation == "scalar_metadata":
        payload["step"] = 2049
    elif mutation == "duplicate_manifest":
        metadata["adapter_manifest"]["tensors"].append(
            metadata["adapter_manifest"]["tensors"][0]
        )
    with pytest.raises(ValueError):
        run((payload, metadata, config, alpha))


def test_inspection_has_no_gpu_side_effect():
    assert not torch.cuda.is_initialized()
    run(fixture())
    assert not torch.cuda.is_initialized()


def test_metadata_snapshot_rejects_changed_digest_and_symlink(tmp_path):
    path = tmp_path / "sample.json"
    path.write_bytes(b"{}")
    binding = {"bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}
    assert inspection.snapshot(path, binding) == b"{}"
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="digest"):
        inspection.snapshot(path, binding)
    linked = tmp_path / "linked.json"
    linked.symlink_to(path)
    with pytest.raises(OSError):
        inspection.snapshot(linked, binding)


def request_fixture(monkeypatch):
    """Real immutable failure/validation documents, with prospective review fixtures."""
    remote = inspection.ROOT / "endpoint-recovery-v1/code-v1"
    payloads = {}

    def add(key, name, value):
        raw = (
            value
            if isinstance(value, bytes)
            else (json.dumps(value, sort_keys=True) + "\n").encode()
        )
        path = remote / name
        payloads[str(path)] = raw
        request[key] = {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    request = {
        "schema": "olmo-granite-two-source-gate-endpoint-inspection-request/v1",
        "original_phase_returncode": 1,
        "metadata_validated": True,
        "flags": inspection.FLAGS,
    }
    for key, name, source in (
        (
            "inspection_code",
            "inspect_endpoints_cpu.py",
            ROOT / "inspect_endpoints_cpu.py",
        ),
        ("plan", "RECOVERY-PLAN.md", ROOT / "RECOVERY-PLAN.md"),
        (
            "metadata_validation",
            "metadata-validation-result-v1.json",
            ROOT / "metadata-validation-result-v1.json",
        ),
        (
            "metadata_review",
            "metadata-validator-review-v1.json",
            ROOT / "metadata-validator-review-v1.json",
        ),
        (
            "failure_evidence",
            "failure-evidence-v1.json",
            ROOT.parent / "failure-evidence-v1.json",
        ),
    ):
        add(key, name, source.read_bytes())
    for key, name in (
        ("config", "protocol-h100-v1.json"),
        ("producer", "training_phase.py"),
    ):
        raw = (ROOT.parent / name).read_bytes()
        request[key] = {
            "path": str(inspection.ROOT / "code-v1" / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    add(
        "plan_review",
        "recovery-plan-review-v1.json",
        {
            "schema": "olmo-granite-two-source-gate-endpoint-recovery-plan-review/v1",
            "verdict": "APPROVE_CPU_ONLY_ENDPOINT_RECOVERY_PLAN",
            "approved": True,
            "plan": request["plan"],
            **inspection.FLAGS,
        },
    )
    add(
        "inspection_review",
        "inspection-code-review-v1.json",
        {
            "schema": "olmo-granite-two-source-gate-endpoint-inspection-code-review/v1",
            "verdict": "APPROVE_CPU_ONLY_ENDPOINT_INSPECTION",
            "approved": True,
            "inspector": request["inspection_code"],
            **inspection.FLAGS,
        },
    )
    failure = json.loads(payloads[request["failure_evidence"]["path"]])
    validation = json.loads(payloads[request["metadata_validation"]["path"]])
    request["failure_files"] = failure["files"]
    request["endpoint_stats"] = {
        Path(row["path"]).parent.name: row for row in failure["tensor_stat_inventory"]
    }
    request["source_stats_sha256"] = inspection.canonical(
        sorted(validation["source_stat_identities"], key=lambda row: row["path"])
    )
    request["historical_checkpoint_stats"] = {
        row["path"]: row
        for row in (
            validation["initialized_checkpoint_stat"],
            validation["seeded_control_checkpoint_stat"],
        )
    }

    def snapshot(path, expected):
        raw = payloads[str(path)]
        if (
            len(raw) != expected["bytes"]
            or hashlib.sha256(raw).hexdigest() != expected["sha256"]
        ):
            raise ValueError("staged prerequisite changed")
        return raw

    monkeypatch.setattr(inspection, "snapshot", snapshot)
    return request, payloads, add


def test_real_metadata_prerequisite_gate_passes_without_tensor_reads(monkeypatch):
    request, _, _ = request_fixture(monkeypatch)
    validated = inspection.verify_request(request)
    assert validated["metadata_validation"]["updates_verified_per_arm"] == 2048


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_review",
        "extra_key",
        "unapproved_plan",
        "tampered_bytes",
        "stale_result",
        "changed_failure_inventory",
        "wrong_source_stats",
        "wrong_checkpoint_stats",
    ],
)
def test_inspect_prerequisite_rejection_precedes_output_and_endpoint_access(
    monkeypatch, mutation
):
    request, payloads, add = request_fixture(monkeypatch)
    if mutation == "missing_review":
        del request["inspection_review"]
    elif mutation == "extra_key":
        request["skip_review"] = True
    elif mutation == "unapproved_plan":
        value = json.loads(payloads[request["plan_review"]["path"]])
        value["approved"] = False
        add("plan_review", "recovery-plan-review-v1.json", value)
    elif mutation == "tampered_bytes":
        payloads[request["inspection_review"]["path"]] += b" "
    elif mutation == "stale_result":
        value = json.loads(payloads[request["metadata_review"]["path"]])
        value["validated_result"]["sha256"] = "0" * 64
        add("metadata_review", "metadata-validator-review-v1.json", value)
    elif mutation == "changed_failure_inventory":
        request["failure_files"].pop("run.log")
    elif mutation == "wrong_source_stats":
        request["source_stats_sha256"] = "0" * 64
    elif mutation == "wrong_checkpoint_stats":
        request["historical_checkpoint_stats"] = {}
    reached = []
    monkeypatch.setattr(inspection, "host_capacity", lambda: reached.append("host"))
    monkeypatch.setattr(inspection, "write_new", lambda *args: reached.append("write"))
    monkeypatch.setattr(inspection.os, "open", lambda *args: reached.append("open"))
    with pytest.raises(ValueError):
        inspection.inspect(request)
    assert reached == []


@pytest.mark.parametrize(
    "mutation", ["wrong_bytes", "extra_field", "bad_sha", "wrong_path"]
)
def test_checkpoint_binding_rejected_before_endpoint_open(mutation):
    failure = json.loads((ROOT.parent / "failure-evidence-v1.json").read_bytes())
    stat = failure["tensor_stat_inventory"][0]
    arm = Path(stat["path"]).parent.name
    meta = json.loads(
        (
            ROOT.parent
            / f"failure-metadata-v1/run-v1/training/{arm}/adapter-endpoint-{arm}-02048.json"
        ).read_bytes()
    )
    binding = copy.deepcopy(meta["checkpoint"])
    if mutation == "wrong_bytes":
        binding["bytes"] += 1
    elif mutation == "extra_field":
        binding["extra"] = True
    elif mutation == "bad_sha":
        binding["sha256"] = "z" * 64
    elif mutation == "wrong_path":
        binding["path"] += ".other"
    with pytest.raises(ValueError):
        inspection.verify_endpoint_binding(binding, stat, Path(stat["path"]))
