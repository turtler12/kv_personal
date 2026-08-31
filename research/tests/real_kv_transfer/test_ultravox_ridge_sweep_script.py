from __future__ import annotations

import ast
from pathlib import Path


SCRIPT = (
    Path(__file__).parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "fit_evaluate_ultravox_ridge.py"
)


def test_awq_compatibility_is_installed_before_remote_model_load() -> None:
    tree = ast.parse(SCRIPT.read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    ]

    compat_lines = [
        node.lineno
        for node in calls
        if isinstance(node.func, ast.Name)
        and node.func.id == "install_awq_transformers_compat"
    ]
    load_lines = [
        node.lineno
        for node in calls
        if isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_pretrained"
    ]

    assert compat_lines
    assert load_lines
    assert min(compat_lines) < min(load_lines)


def test_awq_compatibility_alias_is_fail_closed() -> None:
    source = SCRIPT.read_text()
    assert "activations.PytorchGELUTanh = activations.GELUTanh" in source
    assert "Transformers exposes neither GELUTanh compatibility class" in source
