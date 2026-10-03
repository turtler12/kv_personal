from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SPEC = importlib.util.spec_from_file_location("mechanism_coordinator_test", Path(__file__).with_name("run.py"))
assert SPEC is not None and SPEC.loader is not None
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)


def test_exact_parent_child_output_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RUN, "ROOT", tmp_path)
    monkeypatch.setattr(RUN, "HERE", tmp_path)
    protocol = {"output_root": "mps-v1"}
    RUN.validate_output(protocol, tmp_path / "mps-v1", child=False)
    RUN.validate_output(protocol, tmp_path / "mps-v1/evaluation", child=True)
    for child, path in ((True, "mps-v1"), (False, "mps-v1/evaluation")):
        with pytest.raises(ValueError, match="parent/child"):
            RUN.validate_output(protocol, tmp_path / path, child=child)
    (tmp_path / "mps-v1").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        RUN.validate_output(protocol, tmp_path / "mps-v1", child=False)


@pytest.mark.parametrize("mode", ["--validate-only", "--child", "--run"])
def test_main_cli_routes_full_stage_paths_without_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    monkeypatch.setattr(RUN, "ROOT", tmp_path)
    monkeypatch.setattr(RUN, "HERE", tmp_path)
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps({"output_root": "mps-v1"}))
    parent = tmp_path / "mps-v1"
    output = parent / "evaluation" if mode == "--child" else parent
    if mode == "--child":
        parent.mkdir()
    checked, stages = [], []
    lock_path = tmp_path / "test-lock"
    with lock_path.open("w+") as lock:
        def verify_fd(_protocol: Any, fd: int) -> None:
            assert os.fstat(fd).st_ino == lock_path.stat().st_ino

        def validate(protocol: Any, out: Path, *, child: bool) -> dict[str, Any]:
            RUN.validate_output(protocol, out, child=child)
            checked.append((child, out))
            return {"old": SimpleNamespace(_validated_lock_fd=verify_fd)}

        def evaluate(_protocol: Any, _validated: Any, out: Path) -> dict[str, Any]:
            stages.append(out)
            return {"rows": 240, "mocked_gpu_body": True}

        def child_process(command: list[str], **kwargs: Any) -> Any:
            assert command[3] == "--child" and kwargs["pass_fds"] == (lock.fileno(),)
            assert kwargs["timeout"] == RUN.CHILD_TIMEOUT_SECONDS
            monkeypatch.setattr(sys, "argv", command[2:])
            code = RUN.main()
            return SimpleNamespace(returncode=code)

        monkeypatch.setattr(RUN, "validate", validate)
        monkeypatch.setattr(RUN, "evaluation", evaluate)
        monkeypatch.setattr(RUN.subprocess, "run", child_process)
        monkeypatch.setattr(sys, "argv", ["run.py", mode, "--protocol", str(path),
                                         "--output", str(output), "--lock-fd", str(lock.fileno())])
        assert RUN.main() == 0
    assert checked[0] == (mode == "--child", output)
    if mode == "--validate-only":
        assert not stages and not output.exists()
    else:
        assert stages == [parent / "evaluation"]
        assert json.loads((output / "DONE.json").read_text())["rows"] == 240


def test_stage_failure_retains_partial_evidence(tmp_path: Path) -> None:
    output = tmp_path / "failed"

    def fail() -> dict[str, Any]:
        (output / "partial.jsonl").write_text('{"measured":true}\n')
        raise RuntimeError("test failure")

    assert RUN.execute_stage(output, fail) == 1
    assert (output / "partial.jsonl").exists() and (output / "FAILED.json").exists()
    assert not (output / "DONE.json").exists()


@pytest.mark.parametrize("fault", ["none", "prefix", "suffix", "answer_boundary"])
def test_token_contract_rejects_identity_and_causal_boundary_errors(fault: str) -> None:
    encode = {"P": [1], "S": [2], "red": [3], "PS": [1, 2], "Sred": [2, 3]}
    def sha(ids: list[int]) -> str:
        return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    case = {"prefix": "P", "suffix": "S", "answer": "red", "target_prefix_tokens": 1,
            "target_suffix_tokens": 1, "target_prefix_ids_sha256": sha([1]),
            "target_suffix_ids_sha256": sha([2])}
    if fault == "prefix":
        encode["P"] = [7]
    elif fault == "suffix":
        encode["S"] = [8]
    elif fault == "answer_boundary":
        encode["Sred"] = [9]
    tokenizer = SimpleNamespace(encode=lambda text, **_kwargs: encode[text])
    if fault == "none":
        RUN.prepare_case_tokens(tokenizer, [case])
        assert case["gold_first_token_id"] == 3
    else:
        with pytest.raises(ValueError):
            RUN.prepare_case_tokens(tokenizer, [case])


def test_child_timeout_is_saved_as_parent_failure(tmp_path: Path) -> None:
    output = tmp_path / "timeout"

    def timeout() -> dict[str, Any]:
        raise subprocess.TimeoutExpired("owned-child", 3600)

    assert RUN.execute_stage(output, timeout) == 1
    assert "TimeoutExpired" in (output / "FAILED.json").read_text()


def test_post_done_exit_write_failure_is_retained_and_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "publication-failure"
    original = RUN.write_json

    def fail_exit(path: Path, value: Any) -> None:
        if path.name == "exit.json":
            path.write_text('{"partial":')
            raise OSError("injected exit publication failure")
        original(path, value)

    monkeypatch.setattr(RUN, "write_json", fail_exit)
    assert RUN.execute_stage(output, lambda: {"rows": 240}) == 1
    assert (output / "DONE.json").is_file()
    failure = json.loads((output / "FAILED.json").read_text())
    assert failure["phase"] == "exit_publication" and failure["terminal_state"] == "failed"
    assert failure["done_file_present"] and failure["exit_file_present"]
    with pytest.raises(RuntimeError, match="incomplete or conflicting"):
        RUN.completed_result(output)


def test_completion_rejects_preparation_file_mutation(tmp_path: Path) -> None:
    unchanged = tmp_path / "bound.txt"
    changed = tmp_path / "preparation.txt"
    unchanged.write_text("unchanged")
    changed.write_text("initial")

    def bind(path: Path) -> dict[str, Any]:
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": RUN.file_sha(path)}

    protocol: dict[str, Any] = {name: bind(unchanged) for name in RUN.DIRECT}
    protocol.update(implementation_files=[bind(unchanged)], preparation_files=[bind(changed)],
                    target_model={"files": [bind(unchanged)]})
    validated = {"protocol_path": unchanged, "protocol_sha256": RUN.file_sha(unchanged)}
    RUN.revalidate_dependencies(protocol, validated)
    changed.write_text("mutated")
    with pytest.raises(ValueError, match="binding changed"):
        RUN.revalidate_dependencies(protocol, validated)


@pytest.mark.parametrize("fault", ["none", "score_binding", "failure_binding", "release_binding",
                                   "failure_kind", "failure_stage", "exit_code", "protocol_identity"])
def test_prior_failed_run_prerequisites_require_reviewed_evidence(
    tmp_path: Path, fault: str,
) -> None:
    recovery = Path(__file__).parent.parent / "heldout-v1/evaluation-recovery-v1"
    names = {"prior_release": "failed-process-release-mps-v2.json",
             "prior_completion_review": "independent-completed-measurements-review-mps-v2.json",
             "prior_failure": "mps-v2/evaluation/FAILED.json",
             "prior_supervisor_exit": "mps-v2-supervisor-exit.json",
             "prior_score": "mps-v2/evaluation/heldout-score.json"}
    protocol, paths, values = {}, {}, {}
    for key, name in names.items():
        original = recovery / name
        protocol[key] = {"path": str(original.relative_to(RUN.ROOT)), "bytes": original.stat().st_size,
                         "sha256": RUN.file_sha(original)}
        values[key] = json.loads(original.read_text())
        paths[key] = tmp_path / (key + ".json")
    if fault == "score_binding":
        values["prior_completion_review"]["scorer_replay"]["score"]["sha256"] = "mismatch"
    elif fault == "failure_binding":
        values["prior_completion_review"]["terminal_failure"]["child_failed"]["bytes"] += 1
    elif fault == "release_binding":
        values["prior_release"]["bindings"]["measurements_review"]["sha256"] = "mismatch"
    elif fault == "failure_kind":
        values["prior_failure"]["error"] = "unrelated failure"
    elif fault == "failure_stage":
        values["prior_failure"]["traceback"] = 'admission("start")'
    elif fault == "exit_code":
        values["prior_supervisor_exit"]["driver_exit_code"] = 0
    elif fault == "protocol_identity":
        values["prior_supervisor_exit"]["protocol_sha256"] = "unreviewed"
    for key, path in paths.items():
        path.write_text(json.dumps(values[key]))
    if fault == "none":
        RUN.validate_prior_evidence(protocol, paths)
    else:
        with pytest.raises(ValueError):
            RUN.validate_prior_evidence(protocol, paths)
