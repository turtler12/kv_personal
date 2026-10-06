from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
V1 = "evaluation-readiness-retry-v1"
V2 = "evaluation-readiness-retry-v2"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_launcher_v2_diff_is_only_the_remote_root() -> None:
    original = (HERE / "launch_evaluation_readiness_retry.py").read_text()
    expected = original.replace(f"/{V1}\"", f"/{V2}\"")
    observed = (HERE / "launch_evaluation_readiness_retry_v2.py").read_text()
    assert observed == expected


def test_operator_v2_diff_is_only_the_local_and_remote_roots() -> None:
    original = (HERE / "operate_evaluation_readiness_retry.py").read_text()
    expected = original.replace(f"{V1}'", f"{V2}'")
    observed = (HERE / "operate_evaluation_readiness_retry_v2.py").read_text()
    assert observed == expected
    assert "code-v1/eval_phase.py" in observed
    assert "code-v1/launch_evaluation.py" in observed


def test_collector_v2_diff_is_only_the_operator_import() -> None:
    original = (HERE / "collect_evaluation_readiness_retry.py").read_text()
    expected = original.replace(
        "import operate_evaluation_readiness_retry as operate",
        "import operate_evaluation_readiness_retry_v2 as operate",
    )
    observed = (HERE / "collect_evaluation_readiness_retry_v2.py").read_text()
    assert observed == expected


def test_v2_modules_share_isolated_roots_and_unchanged_contracts() -> None:
    launcher = _load(
        "launch_evaluation_readiness_retry_v2_tested",
        HERE / "launch_evaluation_readiness_retry_v2.py",
    )
    operator = _load(
        "operate_evaluation_readiness_retry_v2",
        HERE / "operate_evaluation_readiness_retry_v2.py",
    )
    collector = _load(
        "collect_evaluation_readiness_retry_v2_tested",
        HERE / "collect_evaluation_readiness_retry_v2.py",
    )
    original = _load(
        "collect_evaluation_readiness_retry_reference",
        HERE / "collect_evaluation_readiness_retry.py",
    )
    assert launcher.REMOTE_ROOT == str(operator.REMOTE)
    assert operator.ROOT == HERE / V2
    assert collector.ROOT == operator.ROOT
    assert collector.REMOTE_CHECK == original.REMOTE_CHECK
    assert "candidate_validation" not in collector.REMOTE_CHECK
    assert "study_split" not in collector.REMOTE_CHECK
    compile(collector.REMOTE_CHECK, "<evaluation-readiness-retry-v2-check>", "exec")

