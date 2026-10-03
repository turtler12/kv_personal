import ast
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
EVIDENCE = (
    HERE.parent
    / "natural-pure-kl-duration-v1"
    / "retrieved-v1/gh200/run-v1/recipient/evaluation/duration_endpoint"
)


def _module():
    spec = importlib.util.spec_from_file_location(
        "gh200_verifier_repair_v2", HERE / "verify_remote_completion.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _actual_evaluation_check():
    module = _module()
    source = module._remote_code(  # noqa: SLF001
        {"output_root": "/unused", "code": {"driver": {"path": "/c/driver.py"}}},
        ["python"],
    )
    tree = ast.parse(source)
    array = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "array"
    )
    assertion = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert)
        and "adapter-before.json" in ast.unparse(node.test)
    )
    executable = ast.fix_missing_locations(
        ast.Module(body=[array, assertion], type_ignores=[])
    )

    def run(evaluation: Path) -> None:
        exec(
            compile(executable, "<actual-remote-evaluation-check>", "exec"),
            {"evaluation": evaluation, "json": json},
        )

    return run


def test_actual_remote_ast_accepts_real_two_manifest_gh200_evidence():
    before = json.loads((EVIDENCE / "adapter-before.json").read_text())
    after = json.loads((EVIDENCE / "adapter-after.json").read_text())
    assert isinstance(before, list) and len(before) == 2
    assert all(isinstance(row, dict) and row.get("finite") is True for row in before)
    assert before == after
    _actual_evaluation_check()(EVIDENCE)


def test_actual_remote_ast_rejects_nonlist(tmp_path: Path):
    value = {"finite": True}
    (tmp_path / "adapter-before.json").write_text(json.dumps(value))
    (tmp_path / "adapter-after.json").write_text(json.dumps(value))
    with pytest.raises(AssertionError):
        _actual_evaluation_check()(tmp_path)


def test_actual_remote_ast_rejects_mutated_after(tmp_path: Path):
    before = json.loads((EVIDENCE / "adapter-before.json").read_text())
    after = json.loads(json.dumps(before))
    after[1]["finite"] = False
    (tmp_path / "adapter-before.json").write_text(json.dumps(before))
    (tmp_path / "adapter-after.json").write_text(json.dumps(after))
    with pytest.raises(AssertionError):
        _actual_evaluation_check()(tmp_path)


def test_actual_remote_release_rejects_foreign_gpu_pid():
    from types import SimpleNamespace

    source = _module()._remote_code({}, [])
    assertion = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assert) and "gpu_pids" in ast.unparse(node.test)
    )
    executable = compile(
        ast.fix_missing_locations(ast.Module(body=[assertion], type_ignores=[])),
        "<actual-gpu-release>",
        "exec",
    )
    env = {
        "protected": 25085,
        "gpu_pids": {25085},
        "pathlib": SimpleNamespace(
            Path=lambda _path: SimpleNamespace(exists=lambda: True)
        ),
    }
    exec(executable, env)
    env["gpu_pids"] = {25085, 12345}
    with pytest.raises(AssertionError):
        exec(executable, env)
