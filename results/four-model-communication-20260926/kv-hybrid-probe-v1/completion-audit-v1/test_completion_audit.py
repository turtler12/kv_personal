from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "completion_audit", HERE / "completion_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _case_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any], tuple[Any, ...], list[str]]:
    local = tmp_path / "local-run"
    remote = PurePosixPath("/home/ubuntu/model-mesh-20260926/kv-hybrid-probe-v1/cuda-v1")
    mappings = ((remote, local.resolve()),)
    case_ids = [f"case-{index}" for index in range(8)]
    raw_path = local / "raw-rows.jsonl"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_bytes(b"".join(
        (json.dumps({"row": index}) + "\n").encode() for index in range(80)
    ))
    lines = raw_path.read_bytes().splitlines(keepends=True)
    records = []
    for index, case_id in enumerate(case_ids):
        evidence = {
            "schema": audit.CASE_SCHEMA,
            "case_id": case_id,
            "row_count": 10,
            "arms": sorted(audit.ARMS),
            "components": {},
            "spool_committed_bytes": 1,
            "spool_limit_bytes": 2,
            "raw_rows_sha256_through_case": hashlib.sha256(
                b"".join(lines[: (index + 1) * 10])
            ).hexdigest(),
            "quality_certified": False,
            "promotion_allowed": False,
            "training_allowed": False,
        }
        path = local / "case-evidence" / f"{case_id}.json"
        _write(path, evidence)
        records.append({
            "case_id": case_id,
            "path": str(remote / "case-evidence" / f"{case_id}.json"),
            "sha256": audit.sha256(path),
            "bytes": path.stat().st_size,
        })
    science = {"case_ids": case_ids, "case_evidence_files": records}
    return local, science, mappings, case_ids


def test_actual_four_key_producer_shape_is_accepted(tmp_path: Path) -> None:
    local, science, mappings, case_ids = _case_fixture(tmp_path)
    records = audit.validate_case_evidence(local, science, mappings, case_ids)
    assert len(records) == 8
    assert all(set(source) == {"case_id", "path", "sha256", "bytes"}
               for source in science["case_evidence_files"])


@pytest.mark.parametrize("mutation", ["three_keys", "wrong_case", "wrong_hash", "missing"])
def test_case_evidence_mutations_fail_closed(tmp_path: Path, mutation: str) -> None:
    local, science, mappings, case_ids = _case_fixture(tmp_path)
    broken = copy.deepcopy(science)
    if mutation == "three_keys":
        broken["case_evidence_files"][0].pop("case_id")
        match = "four-key producer shape"
    elif mutation == "wrong_case":
        broken["case_evidence_files"][0]["case_id"] = "wrong"
        match = "case_id"
    elif mutation == "wrong_hash":
        broken["case_evidence_files"][0]["sha256"] = "0" * 64
        match = "hash changed"
    else:
        broken["case_evidence_files"].pop()
        match = "exactly eight"
    with pytest.raises(audit.AuditError, match=match):
        audit.validate_case_evidence(local, broken, mappings, case_ids)


def test_remote_mapping_is_explicit_and_cannot_escape(tmp_path: Path) -> None:
    mappings = audit.parse_maps([
        f"/home/ubuntu/model-mesh-20260926={tmp_path.resolve()}"
    ])
    assert audit.resolve_remote(
        "/home/ubuntu/model-mesh-20260926/run/file.json", mappings
    ) == (tmp_path / "run/file.json").resolve()
    with pytest.raises(audit.AuditError, match="no explicit"):
        audit.resolve_remote("/different/root/file.json", mappings)


@pytest.mark.parametrize(
    "mutation",
    [None, "wrong_failure", "pid", "plan_hash", "done", "scorer", "runtime_symlink"],
)
def test_full_audit_scores_complete_failed_run_without_success_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str | None
) -> None:
    run_root, science, run_maps, case_ids = _case_fixture(tmp_path)
    remote_run = run_maps[0][0]
    science.update({
        "schema": audit.SCIENCE_SCHEMA,
        "physical_rows": 80,
        "baseline_rows": 48,
        "oracle_rows": 32,
        "raw_rows": str(remote_run / "raw-rows.jsonl"),
        "raw_rows_sha256": audit.sha256(run_root / "raw-rows.jsonl"),
        "quality_certified": False,
        "promotion_allowed": False,
        "training_allowed": False,
    })
    _write(run_root / "science-result.json", science)
    pid = 1234
    _write(run_root / "FAILED.json", {
        "schema": "kv-hybrid-probe/v1/failed",
        "pid": pid,
        "error_type": "ValueError",
        "error": audit.EXPECTED_FAILURE,
        "quality_certified": False,
        "promotion_allowed": False,
    })
    for name in ("cuda-runtime-evidence.jsonl", "cuda-memory.jsonl"):
        (run_root / name).write_text('{"sample":1}\n')
    exit_path = tmp_path / "exit.json"

    input_root = tmp_path / "inputs"
    remote_inputs = PurePosixPath("/home/ubuntu/model-mesh-20260926/audit-inputs")
    selection = input_root / "selection.json"
    tokenization = input_root / "tokenization.json"
    previous_rows = input_root / "previous.jsonl"
    previous_score = input_root / "previous-score.json"
    scorer = input_root / "hybrid_score.py"
    _write(selection, {"selection": True})
    _write(tokenization, {"tokenization": True})
    previous_rows.parent.mkdir(parents=True, exist_ok=True)
    previous_rows.write_text("{}\n" * 384)
    _write(previous_score, {"score": True})
    scorer.write_text("# bound fake scorer for injected-loader audit test\n")
    base_plan = input_root / "plan.json"
    _write(base_plan, {"bindings": {
        "selection": {"path": str(remote_inputs / "selection.json"),
                      "sha256": audit.sha256(selection)},
        "tokenization": {"path": str(remote_inputs / "tokenization.json"),
                         "sha256": audit.sha256(tokenization)},
    }})

    def bound(path: Path) -> dict[str, Any]:
        return {"path": str(remote_inputs / path.name), "sha256": audit.sha256(path),
                "bytes": path.stat().st_size}

    protocol = {
        "schema": "kv-hybrid-probe/v1",
        "case_ids": case_ids,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_allowed": False,
        "network_allowed": False,
        "bindings": {
            "base_plan": bound(base_plan),
            "previous_rows": bound(previous_rows),
            "previous_score": bound(previous_score),
        },
        "code_files": {"hybrid_score.py": bound(scorer)},
    }
    protocol_path = tmp_path / "protocol.json"
    _write(protocol_path, protocol)
    protocol_sha = audit.sha256(protocol_path)
    _write(run_root / "RUN.json", {"schema": "kv-hybrid-probe/v1/run", "pid": pid,
                                    "protocol_sha256": protocol_sha})
    _write(exit_path, {"schema": "kv-hybrid-probe-exit/v1", "pid": pid,
                       "plan_file_sha256": protocol_sha, "returncode": 1,
                       "driver_running_at_monitor_exit": False,
                       "monitor_error": None, "quality_certified": False})
    monkeypatch.setattr(audit, "APPROVED_PROTOCOL_SHA256", protocol_sha)
    monkeypatch.setattr(audit, "APPROVED_SCORER_SHA256", audit.sha256(scorer))
    if mutation == "wrong_failure":
        failed = json.loads((run_root / "FAILED.json").read_text())
        failed["error"] = "different"
        (run_root / "FAILED.json").write_text(json.dumps(failed) + "\n")
    elif mutation == "pid":
        exited = json.loads(exit_path.read_text())
        exited["pid"] += 1
        exit_path.write_text(json.dumps(exited) + "\n")
    elif mutation == "plan_hash":
        exited = json.loads(exit_path.read_text())
        exited["plan_file_sha256"] = "0" * 64
        exit_path.write_text(json.dumps(exited) + "\n")
    elif mutation == "done":
        _write(run_root / "DONE.json", {"invalid": True})
    elif mutation == "runtime_symlink":
        path = run_root / "cuda-memory.jsonl"
        target = tmp_path / "linked-memory.jsonl"
        target.write_text(path.read_text())
        path.unlink()
        path.symlink_to(target)

    def loader(path: Path):  # type: ignore[no-untyped-def]
        assert path == scorer.resolve()

        def score(rows: list[Any], historical: list[Any], *_: Any) -> dict[str, Any]:
            assert len(rows) == 80 and len(historical) == 384
            return {"schema": "kv-hybrid-probe-report/v1", "quality_certified": False,
                    "promotion_allowed": mutation == "scorer", "training_allowed": False}

        return score

    mappings = (*run_maps, (remote_inputs, input_root.resolve()))
    if mutation is not None:
        match = {
            "wrong_failure": "terminal evidence",
            "pid": "terminal evidence",
            "plan_hash": "terminal evidence",
            "done": "success evidence",
            "scorer": "invalid report",
            "runtime_symlink": "not a regular file",
        }[mutation]
        with pytest.raises(audit.AuditError, match=match):
            audit.audit(run_root, exit_path, protocol_path, mappings,
                        scorer_loader=loader)
        return
    report = audit.audit(
        run_root, exit_path, protocol_path, mappings, scorer_loader=loader
    )
    assert report["evaluation_valid"] is True
    assert report["terminal_status"] == "FAILED-post-measurement-integration"
    assert report["final_cleanup_verified"] is False
    assert report["quality_certified"] is False
