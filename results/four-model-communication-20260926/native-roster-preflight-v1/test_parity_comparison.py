"""CPU tests for the retrieved cross-host native parity barrier."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("native_roster_parity_tested", HERE / "parity_comparison.py")
assert SPEC is not None and SPEC.loader is not None
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _bind(path: Path, remote: Path | None = None) -> dict[str, Any]:
    return {
        "path": str((remote or path).resolve()),
        "bytes": path.stat().st_size,
        "sha256": P.file_sha256(path),
    }


def _payload() -> dict[str, Any]:
    wrappers = []
    for index, category in enumerate(("comparison", "lookup", "prose", "relation")):
        case_id = f"parity-{index}"
        wrappers.append({
            "case_id": case_id,
            "split": "parity",
            "category": category,
            "record_count": 8,
            "case": {"id": case_id},
        })
    value = {
        "schema": "four-model-native-roster-preflight-data/v1",
        "parity_cases": wrappers,
        "quality_certified": False,
        "training_authorized": False,
    }
    value["payload_sha256"] = P.canonical_sha256(value)
    return value


def _protocol(tmp_path: Path, host: str, payload_path: Path) -> tuple[Path, dict[str, Any]]:
    output_root = Path(f"/remote/{host}")
    manifest = HERE / "roster-manifest-v1.json"
    value = {
        "schema": P.PROTOCOL_SCHEMA,
        "worker_id": host,
        "models": ["granite", "olmo2", "phi3", "qwen3"],
        "assigned_aliases": ["qwen3", "phi3"] if host == "gh200" else ["granite", "olmo2"],
        "seed": 2_026_093_003,
        "checkpoint_load_dtype": "float16",
        "execution_dtype": "float32",
        "attention": "eager",
        "maximum_prefix_tokens": 1536,
        "maximum_total_tokens": 2048,
        "output_root": str(output_root),
        "data": _bind(payload_path, Path("/remote/input/cases-v1.json")),
        "manifest": _bind(manifest, Path("/remote/input/roster-manifest-v1.json")),
        "phases": {
            "parity": {"aliases": ["phi3"], "cases": 4, "directions": 8, "maximum_forwards": 72},
        },
        "parity_gate": dict(P.CRITERIA),
        "quality_certified": False,
        "training_authorized": False,
        "promotion_allowed": False,
    }
    path = tmp_path / f"{host}-protocol.json"
    _write(path, value)
    return path, value


def _manifest() -> dict[str, Any]:
    tensor = {
        "name": "weight", "shape": [2], "count": 2, "dtype": "torch.float32",
        "device": "cuda", "native_sha256": "b" * 64, "finite": True,
    }
    body = {"tensor_count": 1, "finite": True, "tensors": [tensor]}
    body["manifest_sha256"] = "c" * 64
    return body


def _row(case_id: str, variant: str, nll: float) -> dict[str, Any]:
    token = int(case_id[-1]) + (1 if variant == "counterfactual" else 0)
    return {
        "schema": "native-comparison-calibration-direction/v1",
        "model_id": "phi3",
        "case_id": case_id,
        "split": "parity",
        "category": "fixture",
        "record_count": 8,
        "variant": variant,
        "teacher_nll": nll,
        "gold_ids": [token, 9],
        "teacher_argmax_ids": [token, 9],
        "generated_tokens": [token],
        "generated_token_ids_including_stop": [token, 9],
        "accepted_eos_ids": [9, 10],
        "primary_eos_id": 9,
        "stop_token_id": 9,
        "terminated": True,
        "render_geometry": {
            "prefix_tokens": 3,
            "prefix_ids_sha256": "1" * 64,
            "suffix_tokens": 2,
            "suffix_ids_sha256": "2" * 64,
            "gold_tokens_including_eos": 2,
            "gold_ids_sha256": "3" * 64,
            "teacher_input_tokens": 6,
            "teacher_input_ids_sha256": "4" * 64,
        },
    }


def _worker(
    tmp_path: Path,
    host: str,
    protocol_path: Path,
    protocol: dict[str, Any],
    *,
    nll_offset: float = 0.0,
) -> Path:
    root = tmp_path / f"retrieved-{host}"
    phase = root / "parity-v1"
    model = phase / "phi3"
    model.mkdir(parents=True)
    payload = json.loads((tmp_path / "cases-v1.json").read_text())
    rows = []
    render = {}
    for wrapper in payload["parity_cases"]:
        case_id = wrapper["case_id"]
        render[case_id] = {
            "original": {
                "prefix_tokens": 3, "prefix_ids_sha256": "1" * 64,
                "suffix_tokens": 2, "suffix_ids_sha256": "2" * 64,
                "gold_tokens_including_eos": 2, "gold_ids_sha256": "3" * 64,
                "primary_eos_id": 9, "accepted_eos_ids": [9, 10],
            },
            "counterfactual": {
                "prefix_tokens": 3, "prefix_ids_sha256": "1" * 64,
                "suffix_tokens": 2, "suffix_ids_sha256": "2" * 64,
                "gold_tokens_including_eos": 2, "gold_ids_sha256": "3" * 64,
                "primary_eos_id": 9, "accepted_eos_ids": [9, 10],
            },
            "paired_geometry": {"cache_control_compatible": True},
        }
        for variant in P.VARIANTS:
            row = _row(case_id, variant, 0.2 + nll_offset)
            row["category"] = wrapper["category"]
            rows.append(row)
    _write(model / "render-preflight.json", render)
    manifest = _manifest()
    _write(model / "parameter-before.json", manifest)
    _write(model / "parameter-after.json", manifest)
    (model / "measurements.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    remote_model = Path(protocol["output_root"]) / "parity-v1" / "phi3"
    model_result = {
        "schema": P.MODEL_SCHEMA,
        "phase": "parity",
        "alias": "phi3",
        "model_identity": P.PHI_IDENTITY,
        "cases": 4,
        "directions": 8,
        "forward_count": 16,
        "render_preflight": _bind(model / "render-preflight.json", remote_model / "render-preflight.json"),
        "parameter_before": _bind(model / "parameter-before.json", remote_model / "parameter-before.json"),
        "parameter_after": _bind(model / "parameter-after.json", remote_model / "parameter-after.json"),
        "measurements": _bind(model / "measurements.jsonl", remote_model / "measurements.jsonl"),
        "parameter_manifest_sha256": manifest["manifest_sha256"],
        "recipient_unchanged": True,
        "adapter_loaded": False,
        "source_model_loaded": False,
        "training_performed": False,
        "quality_certified": False,
        "promotion_allowed": False,
        "final_cleanup": {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    }
    _write(model / "result.json", model_result)
    remote_phase = Path(protocol["output_root"]) / "parity-v1"
    worker_result = {
        "schema": P.WORKER_SCHEMA,
        "phase": "parity",
        "worker_id": host,
        "protocol_sha256": P.file_sha256(protocol_path),
        "models": {"phi3": _bind(model / "result.json", remote_model / "result.json")},
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "parity_gate": None,
        "resources_final": {"own_bytes": 0},
    }
    _write(phase / "result.json", worker_result)
    pid = 9001 if host == "gh200" else 9002
    _write(phase / "RUN.json", {
        "pid": pid, "phase": "parity", "protocol_sha256": P.file_sha256(protocol_path),
    })
    _write(phase / "DONE.json", {
        "pid": pid, "result_sha256": P.file_sha256(phase / "result.json"),
        "quality_certified": False,
    })
    _write(root / "parity-v1.exit.json", {
        "pid": pid, "monitor_pid": pid + 100, "returncode": 0, "error": None,
        "driver_running": False, "protocol_sha256": P.file_sha256(protocol_path),
        "quality_certified": False,
    })
    assert remote_phase.name == "parity-v1"
    return root


@pytest.fixture
def evidence(tmp_path: Path) -> dict[str, Any]:
    payload_path = tmp_path / "cases-v1.json"
    _write(payload_path, _payload())
    gh_protocol_path, gh_protocol = _protocol(tmp_path, "gh200", payload_path)
    h100_protocol_path, h100_protocol = _protocol(tmp_path, "h100", payload_path)
    gh_root = _worker(tmp_path, "gh200", gh_protocol_path, gh_protocol)
    h100_root = _worker(tmp_path, "h100", h100_protocol_path, h100_protocol, nll_offset=0.0005)
    return {
        "gh_root": gh_root,
        "h100_root": h100_root,
        "gh_protocol": gh_protocol_path,
        "h100_protocol": h100_protocol_path,
    }


def _compare(evidence: dict[str, Any]) -> dict[str, Any]:
    return P.compare_parity(
        evidence["gh_root"], evidence["h100_root"],
        evidence["gh_protocol"], evidence["h100_protocol"],
    )


def _mutate_json(path: Path, mutation: Callable[[dict[str, Any]], None]) -> None:
    value = json.loads(path.read_text())
    mutation(value)
    _write_replace(path, value)


def _write_replace(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _rebind_worker(root: Path) -> None:
    phase = root / "parity-v1"
    model = phase / "phi3"
    result = json.loads((model / "result.json").read_text())
    remote_model = Path(result["measurements"]["path"]).parent
    for name, filename in (
        ("render_preflight", "render-preflight.json"),
        ("parameter_before", "parameter-before.json"),
        ("parameter_after", "parameter-after.json"),
        ("measurements", "measurements.jsonl"),
    ):
        result[name] = _bind(model / filename, remote_model / filename)
    before = json.loads((model / "parameter-before.json").read_text())
    result["parameter_manifest_sha256"] = before["manifest_sha256"]
    _write_replace(model / "result.json", result)
    worker = json.loads((phase / "result.json").read_text())
    remote_result = Path(worker["models"]["phi3"]["path"])
    worker["models"]["phi3"] = _bind(model / "result.json", remote_result)
    _write_replace(phase / "result.json", worker)
    done = json.loads((phase / "DONE.json").read_text())
    done["result_sha256"] = P.file_sha256(phase / "result.json")
    _write_replace(phase / "DONE.json", done)


def test_exact_parity_passes_and_binds_hosts(evidence: dict[str, Any], tmp_path: Path) -> None:
    result = _compare(evidence)
    assert result["passed"] is True
    assert result["quality_certified"] is False
    assert result["promotion_allowed"] is False
    assert result["training_performed"] is False
    assert result["comparator_sha256"] == P.file_sha256(HERE / "parity_comparison.py")
    assert result["manifest_sha256"] == json.loads(
        evidence["gh_protocol"].read_text()
    )["manifest"]["sha256"]
    assert result["failed_checks"] == []
    assert result["criteria"] == P.CRITERIA
    assert result["details"]["maximum_observed_abs_nll_delta"] == pytest.approx(0.0005)
    assert result["details"]["all_checks_passed"] is True
    assert all(result["checks"].values())
    assert result["model_lineage"]["identity"] == P.PHI_IDENTITY
    assert result["hosts"]["gh200"]["strict_zero_cleanup"] is True
    output = tmp_path / "parity-result.json"
    P._write_new(output, result)
    with pytest.raises(P.ParityComparisonError, match="new file"):
        P._write_new(output, result)


def test_scientific_mismatch_returns_failed_receipt(evidence: dict[str, Any]) -> None:
    rows = evidence["h100_root"] / "parity-v1/phi3/measurements.jsonl"
    values = [json.loads(line) for line in rows.read_text().splitlines()]
    values[0]["teacher_nll"] += 0.01
    values[1]["generated_tokens"] = [999]
    values[1]["generated_token_ids_including_stop"] = [999, 9]
    rows.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in values))
    _rebind_worker(evidence["h100_root"])
    result = _compare(evidence)
    assert result["passed"] is False
    assert result["checks"]["maximum_abs_nll_delta"] is False
    assert result["checks"]["identical_generated_ids"] is False
    assert result["details"]["failed_checks"] == [
        "identical_generated_ids", "maximum_abs_nll_delta",
    ]
    assert result["failed_checks"] == result["details"]["failed_checks"]


@pytest.mark.parametrize(
    ("relative", "mutation", "message"),
    [
        ("parity-v1.exit.json", lambda value: value.__setitem__("returncode", 1), "lifecycle"),
        ("parity-v1/DONE.json", lambda value: value.__setitem__("result_sha256", "0" * 64), "lifecycle"),
        ("parity-v1/phi3/result.json", lambda value: value["final_cleanup"].__setitem__("reserved_bytes", 1), "Phi-3 result"),
    ],
)
def test_lifecycle_cleanup_and_binding_mutations_fail_closed(
    evidence: dict[str, Any], relative: str, mutation: Callable[[dict[str, Any]], None], message: str,
) -> None:
    path = evidence["gh_root"] / relative
    _mutate_json(path, mutation)
    if relative == "parity-v1/phi3/result.json":
        _rebind_worker(evidence["gh_root"])
    with pytest.raises(P.ParityComparisonError, match=message):
        _compare(evidence)


def test_measurement_hash_and_inventory_fail_closed(evidence: dict[str, Any]) -> None:
    measurements = evidence["gh_root"] / "parity-v1/phi3/measurements.jsonl"
    measurements.write_text(measurements.read_text() + measurements.read_text().splitlines()[0] + "\n")
    with pytest.raises(P.ParityComparisonError, match="bound retrieved file changed"):
        _compare(evidence)


def test_bound_parameter_mutation_fails_closed(evidence: dict[str, Any]) -> None:
    before = evidence["gh_root"] / "parity-v1/phi3/parameter-before.json"
    _mutate_json(before, lambda value: value.__setitem__("finite", False))
    with pytest.raises(P.ParityComparisonError, match="bound retrieved file changed"):
        _compare(evidence)


def test_protocol_gate_and_data_binding_fail_closed(evidence: dict[str, Any]) -> None:
    _mutate_json(
        evidence["gh_protocol"],
        lambda value: value["parity_gate"].__setitem__("maximum_abs_nll_delta", 1.0),
    )
    with pytest.raises(P.ParityComparisonError, match="protocol contract"):
        _compare(evidence)


def test_nonfinite_nll_is_invalid_evidence(evidence: dict[str, Any]) -> None:
    rows = evidence["h100_root"] / "parity-v1/phi3/measurements.jsonl"
    values = [json.loads(line) for line in rows.read_text().splitlines()]
    values[0]["teacher_nll"] = float("inf")
    rows.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in values))
    _rebind_worker(evidence["h100_root"])
    with pytest.raises(P.ParityComparisonError, match="nonfinite"):
        _compare(evidence)


def test_model_result_must_match_frozen_phi_identity(evidence: dict[str, Any]) -> None:
    result = evidence["gh_root"] / "parity-v1/phi3/result.json"
    _mutate_json(result, lambda value: value.__setitem__("model_identity", "other/model@revision"))
    _rebind_worker(evidence["gh_root"])
    with pytest.raises(P.ParityComparisonError, match="Phi-3 result"):
        _compare(evidence)


def test_protocol_manifest_identity_is_not_self_asserting(
    evidence: dict[str, Any], tmp_path: Path,
) -> None:
    changed = json.loads((HERE / "roster-manifest-v1.json").read_text())
    changed["models"]["phi3"]["identity"] = "other/model@revision"
    replacement = tmp_path / "changed-roster-manifest-v1.json"
    _write(replacement, changed)
    protocol = json.loads(evidence["h100_protocol"].read_text())
    protocol["manifest"] = _bind(
        replacement, Path("/remote/input/changed-roster-manifest-v1.json")
    )
    _write_replace(evidence["h100_protocol"], protocol)
    with pytest.raises(P.ParityComparisonError, match="manifest identity"):
        _compare(evidence)


def test_parameter_manifest_mismatch_is_failed_parity(evidence: dict[str, Any]) -> None:
    model = evidence["h100_root"] / "parity-v1/phi3"
    manifest = json.loads((model / "parameter-before.json").read_text())
    manifest["tensors"][0]["native_sha256"] = "d" * 64
    body = dict(manifest)
    body.pop("manifest_sha256")
    manifest["manifest_sha256"] = P.canonical_sha256(body)
    _write_replace(model / "parameter-before.json", manifest)
    _write_replace(model / "parameter-after.json", manifest)
    _rebind_worker(evidence["h100_root"])
    result = _compare(evidence)
    assert result["passed"] is False
    assert result["checks"]["identical_parameter_manifest"] is False
    assert result["details"]["failed_checks"] == ["identical_parameter_manifest"]
