from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any


HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_operator_diff_is_only_the_two_admission_retry_roots() -> None:
    original = (HERE / "operate_training.py").read_text()
    expected = original.replace("training-v1'", "training-admission-retry-v1'")
    observed = (HERE / "operate_training_admission_retry.py").read_text()
    assert observed == expected
    assert "code-v1/train_phase.py" in observed
    assert "code-v1/launch_training.py" in observed
    assert "protocol-h100-v1.json" in observed


def test_collector_diff_is_only_the_operator_import() -> None:
    original = (HERE / "collect_training_v2.py").read_text()
    expected = original.replace(
        "import operate_training as operate",
        "import operate_training_admission_retry as operate",
    )
    observed = (HERE / "collect_training_admission_retry.py").read_text()
    assert observed == expected


def test_retry_collector_uses_isolated_roots_and_unchanged_remote_checker() -> None:
    operator = _load(
        "operate_training_admission_retry",
        HERE / "operate_training_admission_retry.py",
    )
    retry = _load(
        "collect_training_admission_retry_tested",
        HERE / "collect_training_admission_retry.py",
    )
    original = _load("collect_training_v2_reference", HERE / "collect_training_v2.py")
    assert operator.ROOT == HERE / "training-admission-retry-v1"
    assert str(operator.REMOTE).endswith(
        "/olmo-granite-route-v1/training-admission-retry-v1"
    )
    assert retry.ROOT == operator.ROOT
    assert retry.REMOTE_CHECK == original.REMOTE_CHECK
    compile(retry.REMOTE_CHECK, "<training-admission-retry-remote-check>", "exec")

