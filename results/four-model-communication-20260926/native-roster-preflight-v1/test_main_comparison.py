"""CPU tests for the complete four-model native screening postprocessor."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("native_roster_main_tested", HERE / "main_comparison.py")
assert SPEC is not None and SPEC.loader is not None
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _bind(path: Path, remote: Path | None = None) -> dict[str, Any]:
    return {
        "path": str((remote or path).resolve()),
        "bytes": path.stat().st_size,
        "sha256": M.P.file_sha256(path),
    }


def _protocol(tmp_path: Path, host: str, data: Path) -> tuple[Path, dict[str, Any]]:
    prepare = HERE / "prepare_data.py"
    manifest = HERE / "roster-manifest-v1.json"
    parity_comparator = HERE / "parity_comparison.py"
    value = {
        "schema": M.P.PROTOCOL_SCHEMA,
        "worker_id": host,
        "models": list(M.ROSTER),
        "assigned_aliases": list(M.HOST_ALIASES[host]),
        "seed": 2_026_093_003,
        "checkpoint_load_dtype": "float16",
        "execution_dtype": "float32",
        "attention": "eager",
        "maximum_prefix_tokens": 1536,
        "maximum_total_tokens": 2048,
        "output_root": f"/remote/{host}",
        "data": _bind(data, Path("/remote/input/cases-v1.json")),
        "manifest": _bind(manifest, Path("/remote/input/roster-manifest-v1.json")),
        "parity_comparator": _bind(
            parity_comparator, Path("/remote/code/parity_comparison.py")
        ),
        "code": {"prepare": _bind(prepare, Path("/remote/code/prepare_data.py"))},
        "phases": {
            "parity": {"aliases": ["phi3"], "cases": 4, "directions": 8, "maximum_forwards": 72},
            "evaluation": {"aliases": list(M.ROSTER), "cases": 64, "directions": 128, "maximum_forwards": 1152},
        },
        "parity_gate": dict(M.P.CRITERIA),
        "quality_certified": False,
        "training_authorized": False,
        "promotion_allowed": False,
    }
    path = tmp_path / f"{host}-protocol.json"
    _write(path, value)
    return path, value


def _gate(
    gh_protocol: Path, h100_protocol: Path, protocol: dict[str, Any],
) -> dict[str, Any]:
    parameter_sha = "f" * 64
    return {
        "schema": M.P.SCHEMA,
        "passed": True,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "comparator_sha256": protocol["parity_comparator"]["sha256"],
        "protocol_sha256s": [
            M.P.file_sha256(gh_protocol), M.P.file_sha256(h100_protocol),
        ],
        "data_sha256": protocol["data"]["sha256"],
        "manifest_sha256": protocol["manifest"]["sha256"],
        "criteria": dict(M.P.CRITERIA),
        "hosts": {
            "gh200": {"returncode": 0, "model_identity": M.P.PHI_IDENTITY,
                      "parameter_manifest_sha256": parameter_sha},
            "h100": {"returncode": 0, "model_identity": M.P.PHI_IDENTITY,
                     "parameter_manifest_sha256": parameter_sha},
        },
        "model_lineage": {
            "identity": M.P.PHI_IDENTITY,
            "parameter_manifest_sha256s": {"gh200": parameter_sha, "h100": parameter_sha},
        },
        "checks": {name: True for name in M.PARITY_CHECKS},
        "failed_checks": [],
        "details": {"all_checks_passed": True},
    }


def _manifest() -> dict[str, Any]:
    body = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [{
            "name": "weight", "shape": [2], "count": 2,
            "dtype": "torch.float32", "device": "cuda",
            "native_sha256": "a" * 64, "finite": True,
        }],
    }
    body["manifest_sha256"] = M.P.canonical_sha256(body)
    return body


def _row(wrapper: dict[str, Any], alias: str, variant: str) -> dict[str, Any]:
    case_id = wrapper["case_id"]
    token = int(M.P.canonical_sha256([case_id, variant])[:4], 16)
    exact = alias == "granite"
    return {
        "schema": "native-comparison-calibration-direction/v1",
        "model_id": alias,
        "case_id": case_id,
        "split": wrapper["split"],
        "category": wrapper["category"],
        "record_count": wrapper["record_count"],
        "variant": variant,
        "teacher_nll": 0.25,
        "gold_ids": [token, 9],
        "teacher_argmax_ids": [token if exact else token + 1, 9],
        "generated_tokens": [token],
        "generated_token_ids_including_stop": [token, 9],
        "accepted_eos_ids": [9, 10],
        "primary_eos_id": 9,
        "stop_token_id": 9,
        "teacher_exact_eos": exact,
        "greedy_exact_answer": True,
        "terminated": True,
        "greedy_primary_eos": True,
        "exact_eos": exact,
        "render_geometry": {
            "prefix_tokens": 10,
            "prefix_ids_sha256": "1" * 64,
            "suffix_tokens": 5,
            "suffix_ids_sha256": "2" * 64,
            "gold_tokens_including_eos": 2,
            "gold_ids_sha256": "3" * 64,
            "teacher_input_tokens": 16,
            "teacher_input_ids_sha256": "4" * 64,
        },
    }


def _model(
    phase: Path,
    remote_phase: Path,
    alias: str,
    payload: dict[str, Any],
    identity: str,
) -> None:
    local = phase / alias
    local.mkdir()
    remote = remote_phase / alias
    render = {}
    rows = []
    for wrapper in payload["cases"]:
        case_id = wrapper["case_id"]
        variant_record = {
            "prefix_tokens": 10,
            "prefix_ids_sha256": "1" * 64,
            "suffix_tokens": 5,
            "suffix_ids_sha256": "2" * 64,
            "gold_tokens_including_eos": 2,
            "gold_ids_sha256": "3" * 64,
            "primary_eos_id": 9,
            "accepted_eos_ids": [9, 10],
        }
        render[case_id] = {
            "original": dict(variant_record),
            "counterfactual": dict(variant_record),
            "paired_geometry": {"cache_control_compatible": True},
        }
        rows.extend(_row(wrapper, alias, variant) for variant in M.VARIANTS)
    _write(local / "render-preflight.json", render)
    manifest = _manifest()
    _write(local / "parameter-before.json", manifest)
    _write(local / "parameter-after.json", manifest)
    (local / "measurements.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    result = {
        "schema": M.P.MODEL_SCHEMA,
        "phase": "evaluation",
        "alias": alias,
        "model_identity": identity,
        "cases": 64,
        "directions": 128,
        "forward_count": 256,
        "render_preflight": _bind(local / "render-preflight.json", remote / "render-preflight.json"),
        "parameter_before": _bind(local / "parameter-before.json", remote / "parameter-before.json"),
        "parameter_after": _bind(local / "parameter-after.json", remote / "parameter-after.json"),
        "measurements": _bind(local / "measurements.jsonl", remote / "measurements.jsonl"),
        "parameter_manifest_sha256": manifest["manifest_sha256"],
        "recipient_unchanged": True,
        "adapter_loaded": False,
        "source_model_loaded": False,
        "training_performed": False,
        "quality_certified": False,
        "promotion_allowed": False,
        "final_cleanup": {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    }
    _write(local / "result.json", result)


def _worker(
    tmp_path: Path,
    host: str,
    protocol_path: Path,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    gate: dict[str, Any],
) -> Path:
    root = tmp_path / f"retrieved-{host}"
    phase = root / "evaluation-v1"
    phase.mkdir(parents=True)
    remote_phase = Path(protocol["output_root"]) / "evaluation-v1"
    roster = json.loads((HERE / "roster-manifest-v1.json").read_text())
    for alias in M.HOST_ALIASES[host]:
        _model(phase, remote_phase, alias, payload, roster["models"][alias]["identity"])
    models = {
        alias: _bind(phase / alias / "result.json", remote_phase / alias / "result.json")
        for alias in M.HOST_ALIASES[host]
    }
    worker_result = {
        "schema": M.P.WORKER_SCHEMA,
        "phase": "evaluation",
        "worker_id": host,
        "protocol_sha256": M.P.file_sha256(protocol_path),
        "models": models,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "parity_gate": gate,
        "resources_final": {"own_bytes": 512 << 20},
    }
    _write(phase / "result.json", worker_result)
    pid = 7101 if host == "gh200" else 7102
    _write(phase / "RUN.json", {
        "pid": pid, "phase": "evaluation",
        "protocol_sha256": M.P.file_sha256(protocol_path),
    })
    _write(phase / "DONE.json", {
        "pid": pid, "result_sha256": M.P.file_sha256(phase / "result.json"),
        "quality_certified": False,
    })
    _write(root / "evaluation-v1.exit.json", {
        "pid": pid, "monitor_pid": pid + 100, "returncode": 0, "error": None,
        "driver_running": False, "protocol_sha256": M.P.file_sha256(protocol_path),
        "quality_certified": False,
    })
    return root


@pytest.fixture
def evidence(tmp_path: Path) -> dict[str, Any]:
    data = HERE / "cases-v1.json"
    payload = json.loads(data.read_text())
    gh_protocol_path, gh_protocol = _protocol(tmp_path, "gh200", data)
    h100_protocol_path, h100_protocol = _protocol(tmp_path, "h100", data)
    gate = _gate(gh_protocol_path, h100_protocol_path, gh_protocol)
    return {
        "gh_root": _worker(
            tmp_path, "gh200", gh_protocol_path, gh_protocol, payload, gate,
        ),
        "h100_root": _worker(
            tmp_path, "h100", h100_protocol_path, h100_protocol, payload, gate,
        ),
        "gh_protocol": gh_protocol_path,
        "h100_protocol": h100_protocol_path,
    }


def _compare(evidence: dict[str, Any]) -> dict[str, Any]:
    return M.compare_main(
        evidence["gh_root"], evidence["h100_root"],
        evidence["gh_protocol"], evidence["h100_protocol"],
    )


def _replace(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _mutate(path: Path, mutation: Callable[[dict[str, Any]], None]) -> None:
    value = json.loads(path.read_text())
    mutation(value)
    _replace(path, value)


def _rebind_model(root: Path, alias: str) -> None:
    phase = root / "evaluation-v1"
    local = phase / alias
    model = json.loads((local / "result.json").read_text())
    remote = Path(model["measurements"]["path"]).parent
    model["measurements"] = _bind(local / "measurements.jsonl", remote / "measurements.jsonl")
    model["parameter_before"] = _bind(local / "parameter-before.json", remote / "parameter-before.json")
    _replace(local / "result.json", model)
    worker = json.loads((phase / "result.json").read_text())
    remote_result = Path(worker["models"][alias]["path"])
    worker["models"][alias] = _bind(local / "result.json", remote_result)
    _replace(phase / "result.json", worker)
    done = json.loads((phase / "DONE.json").read_text())
    done["result_sha256"] = M.P.file_sha256(phase / "result.json")
    _replace(phase / "DONE.json", done)


def test_complete_inventory_uses_bound_summary_and_priority(
    evidence: dict[str, Any], tmp_path: Path,
) -> None:
    result = _compare(evidence)
    assert result["complete"] is True
    assert result["quality_certified"] is False
    assert result["promotion_allowed"] is False
    assert result["training_performed"] is False
    assert result["comparator_sha256"] == M.P.file_sha256(HERE / "main_comparison.py")
    assert result["summary"]["rows"] == 512
    assert result["summary"]["selected_recipient"] == "granite"
    assert result["summary"]["recipient_reports"]["granite"]["native_gate_passed"] is True
    assert result["predeclared_recipient_priority"] == ["granite", "olmo2", "qwen3", "phi3"]
    assert result["data_exposure"]["one_use_internal_validation_retired_from_training"] is True
    assert sum(host["directions"] for host in result["hosts"].values()) == 512
    output = tmp_path / "main-result.json"
    M._write_new(output, result)
    with pytest.raises(M.MainComparisonError, match="new file"):
        M._write_new(output, result)


def test_failed_native_gates_are_valid_completed_science(evidence: dict[str, Any]) -> None:
    rows = evidence["h100_root"] / "evaluation-v1/granite/measurements.jsonl"
    values = [json.loads(line) for line in rows.read_text().splitlines()]
    for row in values[:9]:
        row["teacher_exact_eos"] = False
        row["exact_eos"] = False
        row["teacher_argmax_ids"][0] += 1
    rows.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in values))
    _rebind_model(evidence["h100_root"], "granite")
    result = _compare(evidence)
    assert result["complete"] is True
    assert result["summary"]["recipient_reports"]["granite"]["native_gate_passed"] is False
    assert result["summary"]["selected_recipient"] is None
    assert result["summary"]["bridge_training_eligible"] is False


@pytest.mark.parametrize(
    ("relative", "mutation", "message"),
    [
        ("evaluation-v1.exit.json", lambda value: value.__setitem__("returncode", 1), "lifecycle"),
        ("evaluation-v1/DONE.json", lambda value: value.__setitem__("result_sha256", "0" * 64), "lifecycle"),
        ("evaluation-v1/result.json", lambda value: value.__setitem__("training_performed", True), "worker result"),
    ],
)
def test_lifecycle_mutations_fail_closed(
    evidence: dict[str, Any], relative: str, mutation: Callable[[dict[str, Any]], None], message: str,
) -> None:
    _mutate(evidence["gh_root"] / relative, mutation)
    if relative == "evaluation-v1/result.json":
        done = evidence["gh_root"] / "evaluation-v1/DONE.json"
        _mutate(
            done,
            lambda value: value.__setitem__(
                "result_sha256",
                M.P.file_sha256(evidence["gh_root"] / "evaluation-v1/result.json"),
            ),
        )
    with pytest.raises(M.MainComparisonError, match=message):
        _compare(evidence)


def test_measurement_binding_and_duplicate_fail_closed(evidence: dict[str, Any]) -> None:
    rows = evidence["gh_root"] / "evaluation-v1/qwen3/measurements.jsonl"
    rows.write_text(rows.read_text() + rows.read_text().splitlines()[0] + "\n")
    _rebind_model(evidence["gh_root"], "qwen3")
    with pytest.raises(M.MainComparisonError, match="direction count"):
        _compare(evidence)


def test_parameter_change_fails_after_valid_rebinding(evidence: dict[str, Any]) -> None:
    before = evidence["h100_root"] / "evaluation-v1/olmo2/parameter-before.json"
    _mutate(before, lambda value: value.__setitem__("finite", False))
    _rebind_model(evidence["h100_root"], "olmo2")
    with pytest.raises(M.MainComparisonError, match="parameters changed"):
        _compare(evidence)


def test_embedded_parity_receipt_must_match_across_workers(evidence: dict[str, Any]) -> None:
    result = evidence["h100_root"] / "evaluation-v1/result.json"
    _mutate(result, lambda value: value["parity_gate"]["details"].__setitem__("forged", True))
    done = evidence["h100_root"] / "evaluation-v1/DONE.json"
    _mutate(done, lambda value: value.__setitem__("result_sha256", M.P.file_sha256(result)))
    with pytest.raises(M.MainComparisonError, match="different parity"):
        _compare(evidence)


def test_exact_eos_arithmetic_cannot_be_forged(evidence: dict[str, Any]) -> None:
    rows = evidence["gh_root"] / "evaluation-v1/phi3/measurements.jsonl"
    values = [json.loads(line) for line in rows.read_text().splitlines()]
    values[0]["exact_eos"] = True
    rows.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in values))
    _rebind_model(evidence["gh_root"], "phi3")
    with pytest.raises(M.MainComparisonError, match="exact-EOS arithmetic"):
        _compare(evidence)


def test_wrong_host_model_assignment_is_rejected(evidence: dict[str, Any]) -> None:
    result = evidence["gh_root"] / "evaluation-v1/result.json"
    _mutate(result, lambda value: value["models"].__setitem__("granite", value["models"].pop("qwen3")))
    done = evidence["gh_root"] / "evaluation-v1/DONE.json"
    _mutate(done, lambda value: value.__setitem__("result_sha256", M.P.file_sha256(result)))
    with pytest.raises(M.MainComparisonError, match="worker result"):
        _compare(evidence)


def test_model_result_identity_must_match_roster_manifest(evidence: dict[str, Any]) -> None:
    result = evidence["gh_root"] / "evaluation-v1/qwen3/result.json"
    _mutate(result, lambda value: value.__setitem__("model_identity", "other/model@revision"))
    _rebind_model(evidence["gh_root"], "qwen3")
    with pytest.raises(M.MainComparisonError, match="model result"):
        _compare(evidence)
