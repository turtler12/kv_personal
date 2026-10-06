import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

P = Path(__file__).with_name("operate_evaluation.py")
s = importlib.util.spec_from_file_location("repeat_eval_operator_tested", P)
assert s and s.loader
op = importlib.util.module_from_spec(s)
sys.modules[s.name] = op
s.loader.exec_module(op)


def test_cpu_receipt_exact():
    helpers = sorted(
        (
            "resource_guard",
            "roster_runtime",
            "mesh_architectures",
            "mesh_rendering",
            "continuation_scoring",
            "mesh_adapter",
            "transfer_controls",
            "transfer_runtime",
            "selected_layer_training",
            "fit_probe",
        )
    )
    receipt = {
        "schema": "qwen-granite-repeat-pass-evaluation-cpu-validation/v1",
        "config_sha256": "c" * 64,
        "cpu_validation_passed": True,
        "scope_cases_verified": {"dev": 64, "train": 64},
        "source_files_statted": 128,
        "historical_native_files_statted": 64,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": helpers,
        "torch_imported": True,
        "cuda_initialized": False,
        **op.FLAGS,
    }
    versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    base = SimpleNamespace(
        REMOTE_PYTHON="python",
        _remote_command=lambda *a, **k: SimpleNamespace(stdout=json.dumps(receipt)),
        _remote_python=lambda *a, **k: SimpleNamespace(stdout=json.dumps(versions)),
    )
    assert (
        op.cpu_preflight(base, op.REMOTE / "code-v1/protocol-gh200-v1.json", "c" * 64)[
            "scope_cases_verified"
        ]["train"]
        == 64
    )
    receipt["tensor_values_loaded"] = 1
    with pytest.raises(ValueError, match="preflight"):
        op.cpu_preflight(base, op.REMOTE / "code-v1/protocol-gh200-v1.json", "c" * 64)


def test_readiness_exact():
    files = {
        n: {"sha256": c * 64}
        for n, c in [
            ("evaluate_phase.py", "d"),
            ("launch_evaluation.py", "l"),
            ("collect_evaluation.py", "c"),
            ("compare_repeat_pass.py", "p"),
            ("evaluation-code-review-v1.json", "r"),
            ("retry-amendment-v1.json", "a"),
            ("previous-failure-evidence-v1.json", "f"),
            ("previous-failure-clarification-v1.json", "x"),
        ]
    }
    review = {
        "schema": "qwen-granite-repeat-pass-evaluation-resource-contract-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_EVALUATION_RESOURCE_CONTRACT_RUN",
        "approved": True,
        "config_sha256": "1" * 64,
        "manifest_sha256": "2" * 64,
        "archive_sha256": "3" * 64,
        "driver_sha256": "d" * 64,
        "launcher_sha256": "l" * 64,
        "collector_sha256": "c" * 64,
        "comparator_sha256": "p" * 64,
        "code_review_sha256": "r" * 64,
        "retry_amendment_sha256": "a" * 64,
        "previous_failure_sha256": "f" * 64,
        "failure_clarification_sha256": "x" * 64,
        **op.FLAGS,
    }
    op.validate_review(review, "1" * 64, "2" * 64, "3" * 64, files)
    bad = dict(review)
    bad["approved"] = False
    with pytest.raises(ValueError, match="readiness"):
        op.validate_review(bad, "1" * 64, "2" * 64, "3" * 64, files)


def test_status_counts_actual_scoped_measurement_names(tmp_path):
    evaluation = tmp_path / "run-v1/evaluation"
    evaluation.mkdir(parents=True)
    labels = ("accepted_endpoint_01536", "repeat_pass_endpoint_02496")
    expected = {}
    for scope, counts in (("dev", (3, 4)), ("train", (5, 6))):
        expected[scope] = {}
        for label, count in zip(labels, counts, strict=True):
            (evaluation / f"{scope}-{label}-measurements.jsonl").write_text(
                "{}\n" * count
            )
            expected[scope][label] = count
    tools = tmp_path / "bin"
    tools.mkdir()
    nvidia = tools / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
    nvidia.chmod(0o755)
    completed = subprocess.run(
        [sys.executable, "-c", op.status_script(), str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(tools)},
    )
    assert json.loads(completed.stdout)["evaluation_rows_complete"] == expected
