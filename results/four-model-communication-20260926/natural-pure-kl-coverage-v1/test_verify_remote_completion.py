from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest


def test_actual_remote_readiness_predicates_accept_frozen_nonlaunch_receipt():
    import ast
    import json

    # Execute the actual remote assertions, not a second implementation of them.
    source = module._remote_code({}, [])
    checks: list[ast.stmt] = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assert)
        and any(
            isinstance(child, ast.Name) and child.id == "readiness"
            for child in ast.walk(node)
        )
    ]
    assert len(checks) == 3
    executable = compile(
        ast.Module(
            body=[
                next(
                    node
                    for node in ast.parse(source).body
                    if isinstance(node, ast.Assign)
                    and any(
                        isinstance(target, ast.Name) and target.id == "flags"
                        for target in node.targets
                    )
                )
            ]
            + checks,
            type_ignores=[],
        ),
        "remote-readiness",
        "exec",
    )
    receipt = json.loads((HERE / "plan-data-readiness-v1.json").read_text())
    exec(executable, {"readiness": receipt})
    for key in (
        "launch_approved",
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ):
        with pytest.raises(AssertionError):
            exec(executable, {"readiness": {**receipt, key: True}})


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
        "schema": "natural-pure-kl-coverage-result/v1",
        "training_captures_reused": 2048,
        "training_captures_new": 6144,
        "source_captures_new": 6208,
        "source_captures_total": 8256,
        "inherited_updates": 2048,
        "lineage_total_updates": 10240,
        "dev_captures": 64,
        "updates_per_arm": 8192,
        "training_arms": 1,
        "dev_cases_per_candidate": 64,
        "evaluation_rows": 192,
        "evaluation_candidates": 3,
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
        "endpoint-08192.pt",
        "starting-checkpoint.json",
        "post_update_memory_barrier",
        "post_case_memory_barrier",
        "plan_data_readiness",
        "APPROVE_PROSPECTIVE_PLAN_AND_DATA",
        "ENDPOINT-FROZEN.json",
        "protected_service_present_on_gpu",
    ):
        assert marker in code
