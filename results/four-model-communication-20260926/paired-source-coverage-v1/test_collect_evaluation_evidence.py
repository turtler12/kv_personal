from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "coverage_evidence_collector_test", HERE / "collect_evaluation_evidence.py"
)
assert spec and spec.loader
C = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = C
spec.loader.exec_module(C)


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def absent(_pid: int, _signal: int) -> None:
    raise ProcessLookupError


def fixture(tmp: Path, arm: str = "broad") -> dict[str, Any]:
    source = tmp / f"evaluate-{arm}-v1"
    source.mkdir(parents=True)
    protocol = tmp / f"evaluation-protocol-{arm}-v1.json"
    dump(
        protocol,
        {
            "schema": "paired-source-coverage-evaluation-protocol/v1",
            "arm": arm,
            "output": str(source),
            "expected_rows": 384,
            "training_allowed": False,
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    protocol_sha = digest(protocol)
    dump(source / "RUN.json", {"pid": 101})
    dump(
        source / "evaluation-plan.json",
        {
            "plan_sha256": "a" * 64,
            "bindings": {
                "protocol": {
                    "path": str(protocol),
                    "sha256": protocol_sha,
                    "bytes": protocol.stat().st_size,
                }
            },
        },
    )
    raw = source / "raw-rows.jsonl"
    raw.write_text(
        "".join(
            json.dumps({"case_id": f"dev-{index:02d}", "row": row}) + "\n"
            for index in range(32)
            for row in range(12)
        )
    )
    score = source / "score.json"
    dump(score, {"quality_certified": False})
    dump(source / "cuda-memory.jsonl", {"allocated": 0})
    dump(source / "cuda-runtime-evidence.jsonl", {"event": "cleanup"})
    for index in range(32):
        dump(
            source / "case-evidence" / f"dev-{index:02d}.json",
            {
                "physical_rows": 12,
                "quality_certified": False,
                "content_artifacts": {},
                "norms": {},
            },
        )
    (source / "temporary-case-spool").mkdir()
    result = source / "result.json"
    dump(
        result,
        {
            "schema": "paired-source-endpoint-evaluation-result/v1",
            "physical_rows": 384,
            "runtime_validations": 384,
            "raw_rows_sha256": digest(raw),
            "score_sha256": digest(score),
            "evaluated_checkpoint": {
                "arm": arm,
                "step": 116,
                "sha256": "c" * 64,
            },
            "final_cleanup": {
                "strict_zero_required": True,
                "allocated_after_cublas_clear": 0,
                "reserved_after_cleanup": 0,
            },
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    dump(
        source / "DONE.json",
        {
            "pid": 101,
            "arm": arm,
            "protocol_sha256": protocol_sha,
            "result_sha256": digest(result),
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    dump(source.with_suffix(".dispatch.json"), {"protocol_sha256": protocol_sha})
    dump(
        source.with_suffix(".launch.json"),
        {
            "pid": 101,
            "monitor_pid": 202,
            "protocol_sha256": protocol_sha,
        },
    )
    dump(
        source.with_suffix(".exit.json"),
        {
            "pid": 101,
            "monitor_pid": 202,
            "protocol_sha256": protocol_sha,
            "returncode": 0,
            "error": None,
            "driver_running": False,
        },
    )
    source.with_suffix(".log").write_text("complete\n")
    source.with_suffix(".monitor.log").write_text("monitor complete\n")
    lock = tmp / ".gpu.lock"
    lock.write_text("")
    observed = lock.stat()
    release = source.with_name(source.name + "-release.json")
    dump(
        release,
        {
            "schema": "paired-source-coverage-evaluation-release/v1",
            "arm": arm,
            "pid": 101,
            "protocol_sha256": protocol_sha,
            "result_sha256": digest(result),
            "checkpoint_sha256": "c" * 64,
            "gpu_lane_released": True,
            "owned_pid_absent": True,
            "persistent_lock": {
                "path": str(lock),
                "device": observed.st_dev,
                "inode": observed.st_ino,
                "acquired_after_evaluation": True,
                "unlinked": False,
            },
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    queue = tmp / "queue-v1"
    dump(
        queue / "RUN.json",
        {
            "schema": "paired-source-coverage-evaluation-queue-run/v1",
            "config_sha256": C.QUEUE_CONFIG_SHA256,
            "arms": list(C.ARMS),
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    queue_record = queue / f"{C.ARMS.index(arm):02d}-{arm}.json"
    dump(
        queue_record,
        {
            "arm": arm,
            "index": C.ARMS.index(arm),
            "pid": 101,
            "protocol_sha256": protocol_sha,
            "result_sha256": digest(result),
            "physical_rows": 384,
            "runtime_validations": 384,
            "strict_zero_cleanup": True,
            "checkpoint_sha256": "c" * 64,
            "raw_rows_sha256": digest(raw),
            "score_sha256": digest(score),
            "release": {
                "path": str(release),
                "sha256": digest(release),
                "bytes": release.stat().st_size,
            },
        },
    )
    return {
        "source": source,
        "protocol": protocol,
        "protocol_sha": protocol_sha,
        "protocol_bytes": protocol.stat().st_size,
        "queue": queue_record,
        "output": tmp / "archive",
    }


def collect(paths: dict[str, Any], probe=absent):
    return C.collect_completed_arm(
        arm="broad",
        protocol_path=paths["protocol"],
        protocol_sha256=paths["protocol_sha"],
        protocol_bytes=paths["protocol_bytes"],
        queue_record_path=paths["queue"],
        output=paths["output"],
        process_probe=probe,
    )


def test_collects_only_allowlisted_metadata_with_receipt(tmp_path):
    paths = fixture(tmp_path)
    paths["source"].with_suffix(".dispatch.json").unlink()
    paths["source"].with_suffix(".monitor.log").unlink()
    receipt = collect(paths)
    output = paths["output"]
    assert receipt["file_count"] == 47
    payload = output / "payload"
    assert json.loads((payload / "RECEIPT.json").read_text()) == receipt
    assert (payload / "evaluation/raw-rows.jsonl").is_file()
    assert len(list((payload / "case-evidence").glob("*.json"))) == 32
    assert (payload / "siblings/evaluate-broad-v1.log").is_file()
    assert all(
        row["bytes"] >= 0 and len(row["sha256"]) == 64 for row in receipt["files"]
    )
    with pytest.raises(C.CollectionError, match="nonexclusive"):
        collect(paths)


@pytest.mark.parametrize("unsafe", ["FAILED.json", "weights.pt", "decode-spool.json"])
def test_failed_tensor_or_spool_evidence_is_denied(tmp_path, unsafe):
    paths = fixture(tmp_path)
    dump(paths["source"] / unsafe, {})
    with pytest.raises(C.CollectionError):
        collect(paths)


def test_symlink_and_binary_evidence_are_denied(tmp_path):
    paths = fixture(tmp_path)
    log = paths["source"].with_suffix(".log")
    target = tmp_path / "target.log"
    target.write_text("text\n")
    log.unlink()
    log.symlink_to(target)
    with pytest.raises(C.CollectionError, match="regular file"):
        collect(paths)

    paths = fixture(tmp_path / "binary")
    paths["source"].with_suffix(".log").write_bytes(b"text\0binary")
    with pytest.raises(C.CollectionError, match="binary"):
        collect(paths)


def test_live_owned_process_or_lock_identity_drift_fails_closed(tmp_path):
    paths = fixture(tmp_path)
    with pytest.raises(C.CollectionError, match="remains active"):
        collect(paths, lambda _pid, _sig: None)

    paths = fixture(tmp_path / "lock")
    release = paths["source"].with_name(paths["source"].name + "-release.json")
    value = json.loads(release.read_text())
    value["persistent_lock"]["inode"] += 1
    dump(release, value)
    queue = json.loads(paths["queue"].read_text())
    queue["release"].update(sha256=digest(release), bytes=release.stat().st_size)
    dump(paths["queue"], queue)
    with pytest.raises(C.CollectionError, match="lock identity"):
        collect(paths)


def test_hash_or_completion_counter_drift_fails_closed(tmp_path):
    paths = fixture(tmp_path)
    result = paths["source"] / "result.json"
    value = json.loads(result.read_text())
    value["physical_rows"] = 383
    dump(result, value)
    done = paths["source"] / "DONE.json"
    done_value = json.loads(done.read_text())
    done_value["result_sha256"] = digest(result)
    dump(done, done_value)
    queue = json.loads(paths["queue"].read_text())
    queue["result_sha256"] = digest(result)
    dump(paths["queue"], queue)
    with pytest.raises(C.CollectionError, match="provenance changed"):
        collect(paths)

    paths = fixture(tmp_path / "protocol")
    with pytest.raises(C.CollectionError, match="protocol binding"):
        C.collect_completed_arm(
            arm="broad",
            protocol_path=paths["protocol"],
            protocol_sha256="0" * 64,
            protocol_bytes=paths["protocol_bytes"],
            queue_record_path=paths["queue"],
            output=paths["output"],
            process_probe=absent,
        )


def test_empty_spool_is_required_but_never_archived(tmp_path):
    paths = fixture(tmp_path)
    (paths["source"] / "temporary-case-spool" / "leftover.json").write_text("{}\n")
    with pytest.raises(C.CollectionError, match="spool"):
        collect(paths)

    paths = fixture(tmp_path / "symlink")
    spool = paths["source"] / "temporary-case-spool"
    spool.rmdir()
    spool.symlink_to(tmp_path)
    with pytest.raises(C.CollectionError, match="spool"):
        collect(paths)


def test_source_mutation_during_copy_is_detected_and_unpublished(tmp_path, monkeypatch):
    paths = fixture(tmp_path)
    original = C._copy_one

    def mutate(source, destination, expected):
        if source.name == "evaluate-broad-v1.log":
            source.write_text(source.read_text() + "changed\n")
        return original(source, destination, expected)

    monkeypatch.setattr(C, "_copy_one", mutate)
    with pytest.raises(C.CollectionError, match="changed while copying"):
        collect(paths)
    assert not paths["output"].exists()


def test_commit_race_preserves_foreign_destination(tmp_path, monkeypatch):
    paths = fixture(tmp_path)
    original = C._commit_payload

    def replace_destination(output, staging, owned):
        displaced = output.with_name("displaced-owned-output")
        output.rename(displaced)
        output.mkdir()
        (output / "foreign.txt").write_text("keep\n")
        return original(output, staging, owned)

    monkeypatch.setattr(C, "_commit_payload", replace_destination)
    with pytest.raises(C.CollectionError, match="identity changed"):
        collect(paths)
    assert (paths["output"] / "foreign.txt").read_text() == "keep\n"


def test_size_and_queue_closure_are_bounded(tmp_path, monkeypatch):
    paths = fixture(tmp_path)
    monkeypatch.setattr(C, "MAX_FILE_BYTES", 8)
    with pytest.raises(C.CollectionError, match="size limit"):
        collect(paths)

    monkeypatch.setattr(C, "MAX_FILE_BYTES", 256 << 20)
    paths = fixture(tmp_path / "queue")
    queue_run = paths["queue"].parent / "RUN.json"
    value = json.loads(queue_run.read_text())
    value["config_sha256"] = "0" * 64
    dump(queue_run, value)
    with pytest.raises(C.CollectionError, match="provenance changed"):
        collect(paths)


def test_oversized_file_is_rejected_before_json_parser(tmp_path, monkeypatch):
    paths = fixture(tmp_path)
    result = paths["source"] / "result.json"
    with result.open("r+b") as stream:
        stream.truncate(C.MAX_FILE_BYTES + 1)
    original = C._json

    def guarded(path):
        if path == result:
            raise AssertionError("oversized result reached JSON parser")
        return original(path)

    monkeypatch.setattr(C, "_json", guarded)
    with pytest.raises(C.CollectionError, match="size limit"):
        collect(paths)
