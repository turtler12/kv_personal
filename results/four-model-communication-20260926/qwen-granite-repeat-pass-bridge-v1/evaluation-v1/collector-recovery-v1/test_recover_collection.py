from __future__ import annotations
import base64
import binascii
import copy
import hashlib
import importlib.util
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location(
        "bridge_byte_recovery", HERE / "recover_collection.py"
    )
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fixture(tmp_path):
    m = load()
    destination = tmp_path / "retrieved"
    destination.mkdir()
    files = {f"run-v1/field-{i:02d}.json": b"{}\n" for i in range(16)}
    files.update({f"field-{i:02d}.json": b"{}\n" for i in range(5)})
    files["run.log"] = b"progress 0\rprogress 1\r\ncomplete\n"
    bindings = {
        n: {
            "path": "/remote/" + n,
            "bytes": len(v),
            "sha256": hashlib.sha256(v).hexdigest(),
        }
        for n, v in files.items()
    }
    for n, data in files.items():
        if n == "run.log":
            continue
        path = destination / n
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    closure = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-physical-closure/v1",
        "verdict": "PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE",
        "prehash_metadata_validated": True,
        "contains_tensors": False,
        "strict_zero_cleanup": True,
        "original_lock_released": True,
        "task_pids_absent": [521431, 521432],
        "source_files_statted": 64,
        "source_files_metadata_only": 64,
        "historical_native_files_statted": 64,
        "checkpoint_files_statted": 2,
        "historical_source_files_rehashed": 0,
        "historical_native_files_rehashed": 0,
        "historical_checkpoint_files_rehashed": 0,
        "new_tensor_files": 0,
        "files": {n: bindings[n] for n in files if n.startswith("run-v1/")},
        **m.FLAGS,
    }
    return (
        m,
        destination,
        {
            "closure": closure,
            "files": {n: base64.b64encode(v).decode("ascii") for n, v in files.items()},
            "transport_bindings": bindings,
        },
        files,
    )


def test_byte_transport_changes_only_wire_expression():
    m = load()
    original = m.load(
        "bridge_original_test", m.ROOT / "collect_bridge.py", m.ORIGINAL_SHA
    )
    old = "'files':{n:p.read_text() for n,p in metadata.items()}"
    new = "'files':{n:base64.b64encode(p.read_bytes()).decode('ascii') for n,p in metadata.items()}"
    script = m.byte_transport(original.REMOTE_CHECK)
    assert (
        script.removeprefix("import base64\n").replace(new, old)
        == original.REMOTE_CHECK
    )
    compile(script, "recovery-wire", "exec")


def test_cr_and_crlf_are_preserved_existing_files_not_rewritten(tmp_path):
    m, destination, payload, files = fixture(tmp_path)
    before = {n: (destination / n).stat() for n in files if n != "run.log"}
    original = files["run.log"]
    normalized = original.decode().replace("\r\n", "\n").replace("\r", "\n").encode()
    assert (
        hashlib.sha256(normalized).hexdigest()
        != payload["transport_bindings"]["run.log"]["sha256"]
    )
    m.finish(payload, destination)
    assert (destination / "run.log").read_bytes() == original
    for n, s in before.items():
        now = (destination / n).stat()
        assert (now.st_ino, now.st_mtime_ns) == (s.st_ino, s.st_mtime_ns)
    with pytest.raises(ValueError, match="partial inventory"):
        m.finish(payload, destination)


@pytest.mark.parametrize("tamper", ["encoding", "partial", "binding", "tensor"])
def test_hostile_transport_stops_before_missing_log_write(tmp_path, tamper):
    m, destination, payload, _ = fixture(tmp_path)
    payload = copy.deepcopy(payload)
    if tamper == "encoding":
        payload["files"]["run.log"] = "invalid!"
    elif tamper == "partial":
        (destination / "field-00.json").write_bytes(b"changed")
    elif tamper == "binding":
        payload["transport_bindings"]["run.log"]["sha256"] = "0" * 64
    else:
        payload["closure"]["historical_checkpoint_files_rehashed"] = 1
    with pytest.raises((ValueError, binascii.Error)):
        m.finish(payload, destination)
    assert not (destination / "run.log").exists()
