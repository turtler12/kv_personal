from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "generalization_completion_tested", HERE / "verify_remote_completion.py"
)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def records():
    digest = "protocol"
    result = {
        "schema": "natural-pure-kl-generalization-result/v1",
        "training_captures_reused": 2048,
        "dev_captures": 64,
        "updates_per_arm": 2048,
        "training_arms": 1,
        "dev_cases_per_candidate": 64,
        "evaluation_rows": 128,
        "evaluation_candidates": 2,
        "protocol_sha256": digest,
        "training_only": False,
        "winner_selected": False,
        "generalization_only": True,
        "qualification_allowed": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    work = {
        "pid": 10,
        "result_sha256": "result",
        "protocol_sha256": digest,
        "training_only": False,
        "winner_selected": False,
        "generalization_only": True,
        "qualification_allowed": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    run = {"pid": 10, "protocol_sha256": digest}
    launch = {"pid": 10, "monitor_pid": 11, "protocol_sha256": digest}
    exit_record = {
        "pid": 10,
        "monitor_pid": 11,
        "protocol_sha256": digest,
        "returncode": 0,
        "error": None,
        "timed_out": False,
        "driver_running": False,
        "quality_certified": False,
    }
    return result, work, run, launch, exit_record


def test_terminal_success_envelope():
    module.validate_terminal_records(
        *records(), protocol_sha256="protocol", result_sha256="result"
    )


@pytest.mark.parametrize(
    ("record_index", "field", "value"),
    [
        (0, "evaluation_rows", 127),
        (1, "promotion_allowed", True),
        (3, "pid", 99),
        (4, "returncode", 1),
        (4, "driver_running", True),
    ],
)
def test_terminal_mutations_fail(record_index, field, value):
    values = list(copy.deepcopy(records()))
    values[record_index][field] = value
    with pytest.raises(ValueError, match="terminal"):
        module.validate_terminal_records(
            *values, protocol_sha256="protocol", result_sha256="result"
        )


def test_remote_script_compiles_and_contains_physical_closure():
    protocol = {
        "output_root": "/remote/attempt-v1/gh200",
        "code": {"driver": {"path": "/remote/code-v1/pilot_driver.py"}},
    }
    code = module._remote_code(protocol, ["python", "pilot_driver.py"])
    compile(code, "<remote-completion>", "exec")
    for marker in (
        "physical_source_files",
        "source-files-before.json",
        "source-files-after.json",
        "endpoint-02048.pt",
        "ENDPOINT-FROZEN.json",
        "protected_service_present_on_gpu",
    ):
        assert marker in code
