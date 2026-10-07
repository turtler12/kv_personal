from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "diagnose_normalization.py"
RETRY = ROOT / "diagnose_normalization.py"
SPEC = importlib.util.spec_from_file_location("normalization_python310_retry", RETRY)
assert SPEC and SPEC.loader
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def test_retry_diff_is_only_output_root_and_two_exception_lookups() -> None:
    original = ORIGINAL.read_text()
    expected = original.replace(
        "qwen-granite-input-normalization-diagnostic-v1/attempt-v1",
        "qwen-granite-input-normalization-diagnostic-v1-python310-retry-v1/attempt-v1",
    ).replace("sys.exception()", "sys.exc_info()[1]")
    assert RETRY.read_text() == expected
    assert expected.count("sys.exc_info()[1]") == 2
    assert "sys.exception" not in expected
    assert ".add_note(" not in expected


def test_retry_has_no_unguarded_python311_runtime_api() -> None:
    tree = ast.parse(RETRY.read_text(), feature_version=(3, 10))
    forbidden = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
        and node.attr == "exception"
    ]
    assert forbidden == []
    assert driver.OUTPUT_ROOT.endswith(
        "qwen-granite-input-normalization-diagnostic-v1-python310-retry-v1/attempt-v1"
    )


def test_exc_info_preserves_primary_when_cleanup_also_fails() -> None:
    observed: BaseException | None = None

    def cleanup_failure() -> None:
        raise RuntimeError("cleanup-secondary")

    def exercise() -> None:
        try:
            raise ValueError("measurement-primary")
        finally:
            driver._run_cleanup_steps(
                __import__("sys").exc_info()[1], [("adapter cleanup", cleanup_failure)]
            )

    with pytest.raises(ValueError, match="measurement-primary") as caught:
        exercise()
    observed = caught.value
    assert getattr(observed, "cleanup_notes") == [
        "adapter cleanup: RuntimeError: cleanup-secondary"
    ]


def test_cleanup_without_primary_still_raises_cleanup_failure() -> None:
    def cleanup_failure() -> Any:
        raise RuntimeError("standalone-cleanup")

    with pytest.raises(RuntimeError, match="standalone-cleanup"):
        driver._run_cleanup_steps(None, [("cleanup", cleanup_failure)])
