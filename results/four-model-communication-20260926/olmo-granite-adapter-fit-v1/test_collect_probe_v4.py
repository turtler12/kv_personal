"""Exercise the real remote admission predicate with pre/post CUDA records."""

import ast
import copy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("fit_collector_v4_test", ROOT / "collect_probe_v4.py")
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
CHECK = next(
    node for node in ast.parse(MODULE.REMOTE_CHECK).body
    if isinstance(node, ast.If)
    and "raise RuntimeError('admission changed')" in ast.unparse(node)
)
PREDICATE = compile(ast.Module(body=[CHECK], type_ignores=[]), "remote_admission", "exec")


def admission() -> dict:
    return json.loads((ROOT / "admission-metadata-diagnostic-v1.json").read_text())


def validate(record: dict) -> None:
    config = json.loads((ROOT / "protocol-h100-v1.json").read_text())
    exec(PREDICATE, {"admission": record, "cuda": config["cuda"], "launch": {"pid": 427921}})


def test_recorded_pre_cuda_admission_is_valid() -> None:
    record = admission()
    assert record["own_bytes"] == 0
    assert [row["pid"] for row in record["processes"]] == [68068]
    validate(record)


def test_own_cuda_context_is_also_valid() -> None:
    record = admission()
    record["processes"].append({"pid": 427921, "used_bytes": 512 << 20})
    record["own_bytes"] = 512 << 20
    validate(record)


@pytest.mark.parametrize("mutation", ["unexpected_owner", "missing_protected", "wrong_own_bytes", "insufficient_memory"])
def test_invalid_admission_remains_rejected(mutation: str) -> None:
    record = copy.deepcopy(admission())
    if mutation == "unexpected_owner":
        record["processes"].append({"pid": 999999, "used_bytes": 1})
    elif mutation == "missing_protected":
        record["processes"] = []
    elif mutation == "wrong_own_bytes":
        record["own_bytes"] = 1
    else:
        record["gpu"]["free_bytes"] = 1
    with pytest.raises(RuntimeError, match="admission changed"):
        validate(record)


def test_later_resource_ownership_check_stays_strict() -> None:
    assert "{p['pid'] for p in row['processes']}!={cuda['protected_pid'],launch['pid']}" in MODULE.REMOTE_CHECK
