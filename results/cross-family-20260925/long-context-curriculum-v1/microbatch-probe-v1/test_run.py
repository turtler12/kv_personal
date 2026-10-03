from __future__ import annotations

import hashlib
import fcntl
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).with_name("run.py")
SPEC = importlib.util.spec_from_file_location("microbatch_probe_run", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RUN = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUN
SPEC.loader.exec_module(RUN)


def write_binding(path: Path, payload: bytes = b"x") -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "path": str(path), "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }


class FakeOld:
    def __init__(self, case):
        self.case = case
        self.validated = []

    def validate_protocol(self, base, output):
        self.validated.append((base, output))
        return [{"bucket": 90, "target_prefix_tokens": 93, "id": "short"}, self.case]

    @staticmethod
    def _open_canonical_lock(_base):
        raise AssertionError("not used")

    @staticmethod
    def _validated_lock_fd(_base, _fd):
        return None

    @staticmethod
    def _admit_resources(_base, _output):
        return {"admitted": True}

    @staticmethod
    def _process_conflicts(_patterns):
        return []

    @staticmethod
    def adapter_manifest(_torch, _path):
        return {"adapter": True}

    @staticmethod
    def compare_adapter(_torch, _before, _after):
        return {"nonzero_update": True}


def protocol_fixture(tmp_path: Path, monkeypatch):
    case = {"bucket": 1024, "target_prefix_tokens": 1027, "id": "longest-1027"}
    old = FakeOld(case)
    old_path = tmp_path / "memory_probe.py"
    micro_path = tmp_path / "microbatch_training.py"
    tests_path = tmp_path / "test_microbatch_training.py"
    launcher_path = tmp_path / "run.py"
    plan_path = tmp_path / "PLAN.md"
    failure_path = tmp_path / "FAILED.json"
    for path in (old_path, micro_path, tests_path, launcher_path, plan_path, failure_path):
        path.write_text("placeholder")
    base = {
        "schema": RUN.BASE_SCHEMA,
        "training": {"memory_fraction": RUN.MEMORY_FRACTION},
        "lock_path": "lock", "lock_device": 1, "lock_inode": 2,
        "min_disk_free_bytes": RUN.MIN_DISK_FREE_BYTES,
        "min_memory_free_percent": RUN.MIN_MEMORY_FREE_PERCENT,
        "child_timeout_seconds": RUN.CHILD_TIMEOUT_SECONDS,
    }
    base_path = tmp_path / "protocol-v2.json"
    base_path.write_text(json.dumps(base))
    base_payload = base_path.read_bytes()
    base_binding = {
        "path": str(base_path), "sha256": hashlib.sha256(base_payload).hexdigest(),
        "bytes": len(base_payload),
    }
    output = tmp_path / "output"
    lock = {"lock_path": "lock", "lock_device": 1, "lock_inode": 2}
    protocol = {
        "schema": RUN.SCHEMA, "execution_only": True, "training_enabled": True,
        "quality_certified": False, "conclusions": dict(RUN.CONCLUSIONS),
        "base_protocol": base_binding,
        "old_driver": write_binding(old_path), "launcher": write_binding(launcher_path),
        "microbatch_training": write_binding(micro_path),
        "microbatch_tests": write_binding(tests_path),
        "preparation_files": [write_binding(plan_path), write_binding(failure_path)],
        "output_root": str(output), "selected_case": dict(case),
        "microbatch_change": dict(RUN.MICROBATCH_CHANGE), **lock,
        "min_disk_free_bytes": RUN.MIN_DISK_FREE_BYTES,
        "min_memory_free_percent": RUN.MIN_MEMORY_FREE_PERCENT,
        "child_timeout_seconds": RUN.CHILD_TIMEOUT_SECONDS,
        "conflict_process_patterns": ["conflict"],
    }
    monkeypatch.setattr(RUN, "ROOT", tmp_path)
    monkeypatch.setattr(RUN, "DEFAULT_OLD_DRIVER", old_path)
    monkeypatch.setattr(RUN, "DEFAULT_MICROBATCH", micro_path)
    monkeypatch.setattr(RUN, "DEFAULT_MICROBATCH_TESTS", tests_path)
    monkeypatch.setattr(RUN, "DEFAULT_PLAN", plan_path)
    monkeypatch.setattr(RUN, "DEFAULT_PRIOR_FAILURE", failure_path)
    monkeypatch.setitem(RUN.__dict__, "__file__", str(launcher_path))
    monkeypatch.setattr(RUN, "load_module", lambda path, name: (
        old if path == old_path else SimpleNamespace(microbatch_training_step=lambda **_: {})
    ))
    return protocol, output, old, case


def test_outer_validation_delegates_full_base_validation_and_selects_1027(tmp_path, monkeypatch):
    protocol, output, old, case = protocol_fixture(tmp_path, monkeypatch)
    observed_old, observed_base, observed_case = RUN.validate_protocol(
        protocol, output, output
    )
    assert observed_old is old and observed_case == case
    assert observed_base["schema"] == RUN.BASE_SCHEMA
    assert old.validated == [(observed_base, output)]
    protocol["microbatch_change"]["unchanged_experiment_train"] = True
    with pytest.raises(ValueError, match="execution change"):
        RUN.validate_protocol(protocol, output, output)


def forward_observation():
    expected = [[index, index + 1] for index in range(8)]
    forwards = [{
        "stage": "capture", "input_tokens": 1027, "batch_size": 1,
        "input_ids": [[0] * 1027], "has_past_key_values": False,
        "cache_length": None,
    }]
    forwards.extend({
        "stage": "train", "input_tokens": 2, "batch_size": 1,
        "input_ids": [ids], "has_past_key_values": True, "cache_length": 1027,
    } for ids in expected)
    observation = {
        "training_result": {
            "questions": 8, "target_forwards": 8, "optimizer_steps": 1,
            "loss": 1.0, "grad_norm": 0.5, "finite_grad_norm": True,
        },
        "target_forwards": forwards, "base_weights_frozen": True,
        "adapter_update": {"nonzero_update": True},
    }
    return observation, expected


def test_forward_audit_requires_exact_eight_b1_ids_and_1027_cache():
    observation, expected = forward_observation()
    RUN.validate_observation(observation, expected)
    observation["target_forwards"][4]["input_ids"] = [[999]]
    with pytest.raises(ValueError, match="exact B1 teacher forcing"):
        RUN.validate_observation(observation, expected)
    observation, expected = forward_observation()
    observation["target_forwards"][2]["cache_length"] = 1026
    with pytest.raises(ValueError, match="exact B1 teacher forcing"):
        RUN.validate_observation(observation, expected)


def test_child_lifecycle_preserves_incremental_events_on_failure(tmp_path):
    output = tmp_path / "child"
    old, base, case = object(), {}, {"id": "longest-1027"}

    def fail(_protocol, _old, _base, _case, child_output):
        RUN.append_event(child_output / "events.jsonl", {"type": "memory", "label": "before"})
        raise RuntimeError("oom")

    assert RUN.execute_child({}, old, base, case, output, fail) == 1
    assert json.loads((output / "FAILED.json").read_text())["error"] == "RuntimeError('oom')"
    assert json.loads((output / "exit.json").read_text()) == {
        "exit_code": 1, "status": "failed"
    }
    assert json.loads((output / "events.jsonl").read_text()) == {
        "label": "before", "type": "memory"
    }


def test_orchestrator_passes_one_inherited_lock_fd_and_requires_completion(tmp_path, monkeypatch):
    protocol, output, _old, case = protocol_fixture(tmp_path, monkeypatch)
    lock_path = tmp_path / "canonical.lock"
    lock_path.write_text("persistent")
    lock_stream = lock_path.open("r+")

    class OrchestratorOld:
        @staticmethod
        def _open_canonical_lock(_base):
            return lock_stream

        @staticmethod
        def _process_conflicts(_patterns):
            return []

        @staticmethod
        def adapter_manifest(_torch, _path):
            return {"adapter": True}

        @staticmethod
        def _binding(_binding, _label):
            checkpoint = tmp_path / "best.pt"
            checkpoint.write_bytes(b"checkpoint")
            return checkpoint

    seen = []

    def child(child_output, lock_fd):
        seen.append(lock_fd)
        child_output.mkdir()
        RUN.json_write(child_output / "DONE.json", {"done": True})
        RUN.json_write(child_output / "exit.json", {"exit_code": 0, "status": "done"})
        return 0

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    RUN.orchestrate(
        tmp_path / "protocol.json", protocol, OrchestratorOld(),
        {"checkpoint": {}}, case, output,
        child_runner=child, admission_check=lambda *_: {"admitted": True},
    )
    assert len(seen) == 1
    assert json.loads((output / "DONE.json").read_text()) == {
        "bucket": 1024, "fresh_children": 1
    }
    assert json.loads((output / "exit.json").read_text()) == {
        "exit_code": 0, "status": "done"
    }


def test_closing_parent_descriptor_keeps_inherited_open_description_locked(tmp_path):
    lock_path = tmp_path / "canonical.lock"
    lock_path.write_text("persistent")
    parent = lock_path.open("r+")
    fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inherited_fd = os.dup(parent.fileno())
    contender = lock_path.open("r+")
    try:
        RUN._close_parent_lock(parent)
        with pytest.raises(BlockingIOError):
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.close(inherited_fd)
        inherited_fd = -1
        fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        if inherited_fd >= 0:
            os.close(inherited_fd)
        contender.close()
