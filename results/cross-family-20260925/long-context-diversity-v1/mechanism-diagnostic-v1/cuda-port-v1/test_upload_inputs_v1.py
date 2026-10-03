from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import threading
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mechanism_upload_inputs", HERE / "upload-inputs-v1.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


UPLOAD = _load()


class FakeRun:
    def __init__(self, artifact_dir: Path, *, fail_relative: str | None = None) -> None:
        self.artifact_dir = artifact_dir
        self.fail_relative = fail_relative
        self.commands: list[list[str]] = []
        self._lock = threading.Lock()

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        with self._lock:
            self.commands.append(command)
        if command[0] == str(Path(UPLOAD.sys.executable)):
            stdout = json.dumps({"bytes": 9_968_490_500, "files": 35, "verified": True})
        elif command[0] == "ssh" and command[-2:] == ["python3", "-"]:
            stdout = json.dumps({"free_bytes": 80_000_000_000,
                                 "required_bytes": UPLOAD.RESERVE_BYTES + 2 * 9_968_490_500,
                                 "root_created": str(UPLOAD.REMOTE_ROOT),
                                 "incoming_created": str(UPLOAD.REMOTE_INCOMING)})
        elif command[0] == "ssh":
            stdout = json.dumps({"bytes": 9_968_490_500, "files": 35, "verified": True})
        elif command[0] == "scp":
            source, destination = command[-2:]
            if self.fail_relative is not None and self.fail_relative in destination:
                raise subprocess.CalledProcessError(1, command, stderr="injected copy failure")
            if source == f"{UPLOAD.REMOTE_USER}@{UPLOAD.HOST}:{UPLOAD.REMOTE_RECEIPT}":
                receipt = {
                    "schema": "cross-family-mechanism-cuda-input-staging/v1",
                    "host": UPLOAD.HOST,
                    "destination_root": str(UPLOAD.REMOTE_DESTINATION),
                    "verified_files": 35,
                    "verified_bytes": 9_968_490_500,
                    "exact_staged_closure": True,
                    "all_file_hashes_and_sizes_verified": True,
                    "exclusive_destination": True,
                    "gpu_started": False,
                    "model_loaded": False,
                    "manifest": {"sha256": UPLOAD.MANIFEST_SHA256},
                    "staging_script": {"sha256": UPLOAD.file_sha256(UPLOAD.STAGING)},
                }
                Path(destination).write_text(json.dumps(receipt))
            stdout = ""
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")


def test_dry_run_verifies_local_without_network() -> None:
    fake = FakeRun(HERE)
    result = UPLOAD.dry_run(run=fake)
    assert result["network_used"] is False
    assert result["host"] == "192.222.52.111"
    assert result["files"] == 35 and result["bytes"] == 9_968_490_500
    assert result["required_remote_free_bytes"] == UPLOAD.RESERVE_BYTES + 2 * 9_968_490_500
    assert len(fake.commands) == 1 and fake.commands[0][0] == str(Path(UPLOAD.sys.executable))


def test_success_uses_exact_argument_list_copies_and_durable_records(tmp_path: Path) -> None:
    fake = FakeRun(tmp_path)
    result = UPLOAD.execute(run=fake, artifact_dir=tmp_path)
    assert result["status"] == "done" and result["files"] == 35
    scp = [command for command in fake.commands if command[0] == "scp"]
    assert len(scp) == 38  # manifest + staging script + 35 inputs + receipt retrieval
    assert all("BatchMode=yes" in command and "StrictHostKeyChecking=yes" in command
               and "--" in command for command in scp)
    payload = [command for command in scp if str(UPLOAD.REMOTE_INCOMING) in command[-1]]
    assert len(payload) == 35 and len({command[-1] for command in payload}) == 35
    manifest = json.loads(UPLOAD.MANIFEST.read_text())
    expected_sources = {row["local_resolved_path"] for row in manifest["files"]}
    assert {command[-2] for command in payload} == expected_sources
    exit_record = json.loads((tmp_path / UPLOAD.LOCAL_EXIT.name).read_text())
    assert exit_record["status"] == "done" and exit_record["automatic_retry"] is False
    assert (tmp_path / UPLOAD.LOCAL_START.name).is_file()
    assert (tmp_path / UPLOAD.LOCAL_PROGRESS.name).is_file()
    assert (tmp_path / UPLOAD.LOCAL_RECEIPT.name).is_file()


def test_copy_failure_has_no_retry_or_publication(tmp_path: Path) -> None:
    manifest = json.loads(UPLOAD.MANIFEST.read_text())
    failed = manifest["files"][0]["remote_relative_path"]
    fake = FakeRun(tmp_path, fail_relative=failed)
    with pytest.raises(RuntimeError, match="no retry"):
        UPLOAD.execute(run=fake, artifact_dir=tmp_path)
    payload = [command for command in fake.commands
               if command[0] == "scp" and str(UPLOAD.REMOTE_INCOMING) in command[-1]]
    assert len(payload) == 35
    assert sum(failed in command[-1] for command in payload) == 1
    assert not any(command[0] == "ssh" and str(UPLOAD.REMOTE_STAGING) in command
                   for command in fake.commands)
    assert not (tmp_path / UPLOAD.LOCAL_RECEIPT.name).exists()
    exit_record = json.loads((tmp_path / UPLOAD.LOCAL_EXIT.name).read_text())
    assert exit_record["status"] == "failed" and exit_record["automatic_retry"] is False
    progress = [json.loads(line) for line in
                (tmp_path / UPLOAD.LOCAL_PROGRESS.name).read_text().splitlines()]
    assert sum(row["event"] == "copy-failed" for row in progress) == 1
    assert progress[-1]["event"] == "upload-terminal" and progress[-1]["status"] == "failed"


def test_existing_local_artifact_blocks_before_network(tmp_path: Path) -> None:
    (tmp_path / UPLOAD.LOCAL_EXIT.name).write_text("preserve")
    fake = FakeRun(tmp_path)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        UPLOAD.execute(run=fake, artifact_dir=tmp_path)
    assert len(fake.commands) == 1  # local verify only
    assert (tmp_path / UPLOAD.LOCAL_EXIT.name).read_text() == "preserve"

