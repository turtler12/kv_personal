"""Regression checks for the additive collector recovery."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


original = load("coverage_960_collector_original", "collect_evaluation.py")
recovery = load("coverage_960_collector_recovery", "collect_evaluation_recovery_v1.py")


def test_recovery_is_additive_and_defines_missing_remote_helper() -> None:
    assert "def same_content(left,right):" not in original.REMOTE_CHECK
    assert "def same_content(left,right):" in recovery.REMOTE_CHECK
    assert recovery.REMOTE_CHECK.replace(
        "def same_content(left,right):\n"
        " return isinstance(left,dict) and isinstance(right,dict) and type(left.get('bytes')) is int and left.get('bytes')==right.get('bytes') and isinstance(left.get('sha256'),str) and len(left['sha256'])==64 and left.get('sha256')==right.get('sha256')\n",
        "",
    ) == original.REMOTE_CHECK


def test_actual_remote_prefix_executes_same_content_without_name_error(tmp_path: Path) -> None:
    prefix = recovery.REMOTE_CHECK.split("for name,want in installed.items():", 1)[0]
    script = prefix + "\nassert same_content({'bytes': 1, 'sha256': 'a'*64}, {'bytes': 1, 'sha256': 'a'*64})\nsignal.alarm(0)\nprint('REMOTE_HELPERS_OK')\n"
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), "{}"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "REMOTE_HELPERS_OK"


def test_original_failure_is_exact_prehashed_name_error_evidence() -> None:
    path = ROOT / "evaluation-collector-error-v1.json"
    value = json.loads(path.read_bytes())
    assert recovery.sha256(path) == "402ec193c88ddb4ac874b73a5e8cfb4f41894ea49290a3a582caaa8e3f9b6d33"
    assert value["collector_sha256"] == "ed9bd33401487eca087c8fbbadb6320fe2fc1329f96d15cf0dd009d63e0a182b"
    assert value["stdout_tail"] == ""
    assert value["stderr_tail"].endswith("NameError: name 'same_content' is not defined\n")
    assert "native-tensor-hashes" not in value["stderr_tail"]
    assert all(value[key] is False for key in recovery.FLAGS)


def test_recovery_uses_separate_error_and_canonical_success_paths() -> None:
    source = (ROOT / "collect_evaluation_recovery_v1.py").read_text()
    assert 'ROOT / "retrieved-evaluation-v1"' in source
    assert 'ROOT / "evaluation-physical-closure-v1.json"' in source
    assert 'ROOT / "evaluation-collector-recovery-v1-error.json"' in source
    assert 'ROOT / "evaluation-collector-error-v1.json"' in source
    assert 'receipt["recovery_of_prehashed_failure"]' in source
    assert 'receipt["original_collector_sha256"]' in source
