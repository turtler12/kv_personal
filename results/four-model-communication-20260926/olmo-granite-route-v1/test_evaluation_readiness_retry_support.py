from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
RETRY_NAME = "evaluation-readiness-retry-v1"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_launcher_diff_is_only_the_remote_root() -> None:
    original = (HERE / "launch_evaluation.py").read_text()
    expected = original.replace('/evaluation-v1"', f'/{RETRY_NAME}"')
    observed = (HERE / "launch_evaluation_readiness_retry.py").read_text()
    assert observed == expected
    assert "--monitor" in observed


def test_operator_diff_is_only_the_two_readiness_retry_roots() -> None:
    original = (HERE / "operate_evaluation.py").read_text()
    expected = original.replace("evaluation-v1'", f"{RETRY_NAME}'")
    observed = (HERE / "operate_evaluation_readiness_retry.py").read_text()
    assert observed == expected
    assert "code-v1/eval_phase.py" in observed
    assert "code-v1/launch_evaluation.py" in observed
    assert "protocol-h100-v1.json" in observed


def test_collector_diff_is_only_the_retry_operator_import() -> None:
    original = (HERE / "collect_evaluation_v2.py").read_text()
    expected = original.replace(
        "import operate_evaluation as operate",
        "import operate_evaluation_readiness_retry as operate",
    )
    observed = (HERE / "collect_evaluation_readiness_retry.py").read_text()
    assert observed == expected


def test_retry_modules_share_isolated_roots_and_original_contracts() -> None:
    launcher = _load(
        "launch_evaluation_readiness_retry_tested",
        HERE / "launch_evaluation_readiness_retry.py",
    )
    operator = _load(
        "operate_evaluation_readiness_retry",
        HERE / "operate_evaluation_readiness_retry.py",
    )
    collector = _load(
        "collect_evaluation_readiness_retry_tested",
        HERE / "collect_evaluation_readiness_retry.py",
    )
    original = _load("collect_evaluation_v2_reference", HERE / "collect_evaluation_v2.py")
    assert launcher.REMOTE_ROOT == str(operator.REMOTE)
    assert operator.ROOT == HERE / RETRY_NAME
    assert collector.ROOT == operator.ROOT
    assert collector.REMOTE_CHECK == original.REMOTE_CHECK
    assert launcher.TIMEOUT_SECONDS == 1800
    compile(collector.REMOTE_CHECK, "<evaluation-readiness-retry-check>", "exec")
