from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).with_name("memory_probe.py")
SPEC = importlib.util.spec_from_file_location("curriculum_memory_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def _forwards(prefix: int) -> list[dict]:
    return [
        {"stage": "capture", "input_tokens": prefix, "batch_size": 1,
         "has_past_key_values": False, "cache_length": None},
        {"stage": "train", "input_tokens": 7, "batch_size": 8,
         "has_past_key_values": True, "cache_length": prefix},
        {"stage": "train", "input_tokens": 6, "batch_size": 1,
         "has_past_key_values": True, "cache_length": prefix},
        {"stage": "train", "input_tokens": 1, "batch_size": 1,
         "has_past_key_values": True, "cache_length": prefix + 6},
    ]


def _write(path: Path, data: bytes = b"x") -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _protocol(tmp_path: Path) -> tuple[dict, Path]:
    cases = [
        {"id": f"case-{bucket}-{suffix}", "bucket": bucket,
         "target_prefix_tokens": bucket + extra}
        for bucket in PROBE.BUCKETS for suffix, extra in (("a", 1), ("z", 3), ("b", 3))
    ]
    cases_binding = _write(tmp_path / "train-cases.json", (json.dumps(cases) + "\n").encode())
    cases_binding["selected"] = [
        {"bucket": bucket, "id": f"case-{bucket}-b", "target_prefix_tokens": bucket + 3}
        for bucket in PROBE.BUCKETS
    ]
    helper = _write(tmp_path / "results/cross-family-20260925/length-sweep-v1/run.py")
    launcher = _write(tmp_path / "memory_probe.py")
    checkpoint = _write(tmp_path / "best.pt")
    checkpoint.update({"sha256": PROBE.V8_SHA256, "step": 512})
    # Hash enforcement is exercised independently; use monkeypatch for the known immutable SHA bindings.
    implementation = []
    for name, sha in PROBE.IMPLEMENTATION_SHAS.items():
        item = _write(tmp_path / name)
        item["sha256"] = sha
        implementation.append(item)
    models = {}
    for name in ("source", "target"):
        root = tmp_path / name
        config = _write(root / "config.json")
        tokenizer = _write(root / "tokenizer.json")
        weight = _write(root / "model.safetensors")
        models[name] = {"path": str(root), "config": config, "tokenizer_files": [tokenizer],
                        "files": [config, tokenizer, weight]}
    lock_path = tmp_path / PROBE.CANONICAL_LOCK
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("persistent\n")
    lock_stat = lock_path.stat()
    protocol = {
        "schema": PROBE.SCHEMA, "execution_only": True, "training_enabled": True,
        "quality_certified": False,
        "conclusions": {name: False for name in ("quality", "speed", "training_benefit", "checkpoint_selection")},
        "seed": 20261003, "buckets": list(PROBE.BUCKETS), "training": dict(PROBE.TRAINING),
        "launcher": launcher, "frozen_helper": helper, "implementation_files": implementation,
        "checkpoint": checkpoint, "cases": cases_binding, "models": models,
        "lock_path": str(lock_path), "lock_device": lock_stat.st_dev,
        "lock_inode": lock_stat.st_ino, "conflict_process_patterns": [],
        "min_disk_free_bytes": PROBE.MIN_DISK_FREE_BYTES,
        "min_memory_free_percent": PROBE.MIN_MEMORY_FREE_PERCENT,
        "child_timeout_seconds": PROBE.CHILD_TIMEOUT_SECONDS,
    }
    return protocol, tmp_path / "out"


def _real_sha_except_frozen(monkeypatch, protocol):
    real = PROBE.file_sha
    frozen = {item["path"]: item["sha256"] for item in protocol["implementation_files"]}
    frozen[protocol["checkpoint"]["path"]] = PROBE.V8_SHA256
    monkeypatch.setattr(PROBE, "file_sha", lambda path: frozen.get(str(path), real(path)))


def _admit_test_paths(monkeypatch, protocol):
    real_resolve = Path.resolve
    launcher = real_resolve(Path(protocol["launcher"]["path"]))
    helper = real_resolve(Path(protocol["frozen_helper"]["path"]))
    original_file = PROBE.__dict__["__file__"]
    monkeypatch.setitem(PROBE.__dict__, "__file__", str(launcher))
    monkeypatch.setattr(PROBE, "ROOT", helper.parents[3])
    return original_file


def _parent_protocol(tmp_path: Path, monkeypatch) -> dict:
    monkeypatch.setattr(PROBE, "ROOT", tmp_path)
    lock_path = tmp_path / PROBE.CANONICAL_LOCK
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("persistent\n")
    lock_stat = lock_path.stat()
    return {
        "checkpoint": _write(tmp_path / "best.pt"),
        "lock_path": str(lock_path), "lock_device": lock_stat.st_dev,
        "lock_inode": lock_stat.st_ino, "conflict_process_patterns": [],
        "child_timeout_seconds": PROBE.CHILD_TIMEOUT_SECONDS,
    }


def test_validate_is_cpu_only_selects_longest_lexical_and_rejects_tamper(tmp_path, monkeypatch):
    protocol, output = _protocol(tmp_path)
    _real_sha_except_frozen(monkeypatch, protocol)
    _admit_test_paths(monkeypatch, protocol)
    chosen = PROBE.validate_protocol(protocol, output)
    assert [case["id"] for case in chosen] == [f"case-{bucket}-b" for bucket in PROBE.BUCKETS]
    protocol["seed"] += 1
    with pytest.raises(ValueError, match="seed or bucket"):
        PROBE.validate_protocol(protocol, output)
    protocol["seed"] -= 1
    Path(protocol["frozen_helper"]["path"]).write_text("tampered")
    with pytest.raises(ValueError, match="binding changed"):
        PROBE.validate_protocol(protocol, output)


def test_validate_rejects_schedule_and_declared_case_selection(tmp_path, monkeypatch):
    protocol, output = _protocol(tmp_path)
    _real_sha_except_frozen(monkeypatch, protocol)
    _admit_test_paths(monkeypatch, protocol)
    protocol["training"] = {**PROBE.TRAINING, "steps": 2}
    with pytest.raises(ValueError, match="schedule"):
        PROBE.validate_protocol(protocol, output)
    protocol["training"] = dict(PROBE.TRAINING)
    protocol["cases"]["selected"][0]["id"] = "wrong"
    with pytest.raises(ValueError, match="selected cases"):
        PROBE.validate_protocol(protocol, output)


def test_validate_rejects_incomplete_model_inventory(tmp_path, monkeypatch):
    protocol, output = _protocol(tmp_path)
    _real_sha_except_frozen(monkeypatch, protocol)
    _admit_test_paths(monkeypatch, protocol)
    protocol["models"]["source"]["files"].pop()
    with pytest.raises(ValueError, match="inventory is incomplete"):
        PROBE.validate_protocol(protocol, output)


def test_child_lifecycle_with_mocked_runner(tmp_path):
    protocol = {}
    case = {"id": "case-90", "target_prefix_tokens": 93}
    output = tmp_path / "child"
    result = {"train_event": {"step": 1, "queries": 8, "loss": 1.0, "grad_norm": .2},
              "target_forwards": _forwards(93)}
    assert PROBE.execute_child(protocol, case, 90, output, lambda *_: result) == 0
    assert (output / "RUN.json").exists() and (output / "DONE.json").exists()
    assert json.loads((output / "exit.json").read_text())["exit_code"] == 0

    failed = tmp_path / "failed"
    def explode(*_args):
        raise RuntimeError("boom")
    assert PROBE.execute_child(protocol, case, 90, failed, explode) == 1
    assert (failed / "FAILED.json").exists()
    assert json.loads((failed / "exit.json").read_text())["exit_code"] == 1


def test_mixed_capture_and_train_forward_audit_passes():
    PROBE.validate_observation(
        {"train_event": {"step": 1, "queries": 8, "loss": 1.0, "grad_norm": .2},
         "target_forwards": _forwards(90)}, 90
    )


def test_parent_aborts_remaining_children_and_preserves_failure(tmp_path, monkeypatch):
    protocol = _parent_protocol(tmp_path, monkeypatch)
    cases = [{"id": str(bucket)} for bucket in PROBE.BUCKETS]
    calls = []
    def child(bucket, output):
        calls.append(bucket)
        if bucket == 256:
            output.mkdir()
            PROBE.json_write(output / "FAILED.json", {"specific": "preserved"})
            return 7
        output.mkdir()
        PROBE.json_write(output / "DONE.json", {"bucket": bucket})
        PROBE.json_write(output / "exit.json", {"exit_code": 0, "status": "done"})
        return 0
    with pytest.raises(RuntimeError, match="bucket 256"):
        PROBE.orchestrate(tmp_path / "p.json", protocol, cases, tmp_path / "out", child,
                          lambda _path: {"cpu": True}, lambda *_: {"admitted": True})
    assert calls == [90, 256]
    assert json.loads((tmp_path / "out/bucket-0256/FAILED.json").read_text()) == {"specific": "preserved"}


def test_parent_rejects_zero_return_without_child_completion_records(tmp_path, monkeypatch):
    protocol = _parent_protocol(tmp_path, monkeypatch)
    cases = [{"id": str(bucket)} for bucket in PROBE.BUCKETS]

    def silent_success(_bucket, output):
        output.mkdir()
        return 0

    with pytest.raises(RuntimeError, match="bucket 90"):
        PROBE.orchestrate(
            tmp_path / "p.json", protocol, cases, tmp_path / "out", silent_success,
            lambda _path: {"cpu": True}, lambda *_: {"admitted": True},
        )
    assert (tmp_path / "out/bucket-0090/FAILED.json").exists()


def test_inherited_lock_fd_must_match_bound_canonical_inode(tmp_path, monkeypatch):
    protocol = _parent_protocol(tmp_path, monkeypatch)
    lock_fd = os.open(protocol["lock_path"], os.O_RDWR)
    wrong = tmp_path / "wrong.lock"
    wrong.write_text("wrong\n")
    wrong_fd = os.open(wrong, os.O_RDWR)
    try:
        PROBE._validated_lock_fd(protocol, lock_fd)
        with pytest.raises(RuntimeError, match="does not name the canonical inode"):
            PROBE._validated_lock_fd(protocol, wrong_fd)
    finally:
        os.close(lock_fd)
        os.close(wrong_fd)


def test_parent_passes_locked_fd_to_every_fresh_child(tmp_path, monkeypatch):
    protocol = _parent_protocol(tmp_path, monkeypatch)
    cases = [{"id": str(bucket)} for bucket in PROBE.BUCKETS]
    inherited = []

    def fake_run(command, **kwargs):
        fd = int(command[command.index("--lock-fd") + 1])
        assert kwargs["pass_fds"] == (fd,)
        PROBE._validated_lock_fd(protocol, fd)
        inherited.append(fd)
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        PROBE.json_write(output / "DONE.json", {"ok": True})
        PROBE.json_write(output / "exit.json", {"exit_code": 0, "status": "done"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(PROBE.subprocess, "run", fake_run)
    PROBE.orchestrate(
        tmp_path / "p.json", protocol, cases, tmp_path / "out", baseline_builder=lambda _path: {},
        admission_check=lambda *_: {"admitted": True},
    )
    assert len(inherited) == 4 and len(set(inherited)) == 1


@pytest.mark.parametrize("event,match", [
    ({"step": 1, "queries": 8, "loss": float("nan"), "grad_norm": 1.0}, "nonfinite loss"),
    ({"step": 1, "queries": 8, "loss": 1.0, "grad_norm": 0.0}, "not positive"),
])
def test_observation_rejects_nonfinite_or_zero_gradient(event, match):
    with pytest.raises((ValueError, FloatingPointError), match=match):
        PROBE.validate_observation(
            {"train_event": event, "target_forwards": [
                *_forwards(90),
            ]}, 90
        )


def test_observation_rejects_post_capture_prefix_forward():
    with pytest.raises(ValueError, match="prefix input"):
        PROBE.validate_observation(
            {"train_event": {"step": 1, "queries": 8, "loss": 1.0, "grad_norm": .5},
             "target_forwards": [*_forwards(90),
                                 {"stage": "train", "input_tokens": 90, "batch_size": 1,
                                  "has_past_key_values": True, "cache_length": 90}]}, 90
        )


def test_observation_rejects_post_capture_forward_without_cache():
    forwards = _forwards(90)
    forwards[1] = {**forwards[1], "has_past_key_values": False, "cache_length": None}
    with pytest.raises(ValueError, match="lacks the translated prefix cache"):
        PROBE.validate_observation(
            {"train_event": {"step": 1, "queries": 8, "loss": 1.0, "grad_norm": .5},
             "target_forwards": forwards}, 90
        )


def test_compare_adapter_rejects_nonfinite_changed_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    before = tmp_path / "before.pt"
    after = tmp_path / "after.pt"
    torch.save({"state_dict": {"weight": torch.tensor([1.0, 2.0])}}, before)
    torch.save({"state_dict": {"weight": torch.tensor([1.5, float("nan")])}}, after)
    with pytest.raises(ValueError, match="nonfinite"):
        PROBE.compare_adapter(torch, before, after)
