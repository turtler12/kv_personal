"""Namespace-isolation and bounded-update regressions for trainer v9."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

import run_training_v9 as runner


HERE = Path(__file__).resolve().parent


def _extract(files: dict[str, str], destination: Path) -> None:
    destination.mkdir()
    for name, text in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _source_roots(tmp_path: Path) -> tuple[Path, Path]:
    training = json.loads((HERE / "training-template-v7-deployment.json").read_text())["files"]
    preparation = json.loads((HERE / "preparation-src-v4-deployment.json").read_text())["files"]
    training = dict(training)
    training["run_training_v9.py"] = (HERE / "run_training_v9.py").read_text()
    train_root, prep_root = tmp_path / "training-src", tmp_path / "preparation-src"
    _extract(training, train_root)
    _extract(preparation, prep_root)
    return train_root, prep_root


def _fresh_process(train_root: Path, prep_root: Path, trainer: str) -> subprocess.CompletedProcess[str]:
    code = f"""
from pathlib import Path
import json, sys, torch
import {trainer} as trainer
prep = trainer._load_module(Path({str(prep_root / 'prepare_campaign_v4.py')!r}), '_verified_preparer')
prep_campaign_path = str(Path(prep.campaign.__file__).resolve())
import canonical_qualification_runner_v3 as qualification
sources = qualification.source_index(qualification.load_policy())
print(json.dumps({{
    'cuda_initialized': torch.cuda.is_initialized(),
    'prep_campaign_path': prep_campaign_path,
    'cached_campaign_path': str(Path(qualification.capacity.preparation.__file__).resolve()),
    'qualification_sources': len(sources),
    'prep_root_in_sys_path': {str(prep_root)!r} in sys.path,
}}, sort_keys=True))
"""
    environment = os.environ.copy()
    old_pythonpath = environment.get("PYTHONPATH")
    paths = [str(train_root), str(train_root / "research")]
    if old_pythonpath:
        paths.append(old_pythonpath)
    environment.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(paths),
    )
    return subprocess.run(
        [sys.executable, "-c", code], cwd=train_root, env=environment,
        text=True, capture_output=True, check=False,
    )


def test_genuine_separate_source_roots_reproduce_v7_and_pass_v9(tmp_path: Path) -> None:
    train_root, prep_root = _source_roots(tmp_path)
    failed = _fresh_process(train_root, prep_root, "run_training_v7")
    assert failed.returncode != 0
    assert "attention qualification dependency source origin or bytes differ" in failed.stderr

    passed = _fresh_process(train_root, prep_root, "run_training_v9")
    assert passed.returncode == 0, passed.stderr
    receipt = json.loads(passed.stdout)
    assert receipt["cuda_initialized"] is False
    assert receipt["prep_campaign_path"] == str((prep_root / "prepare_campaign.py").resolve())
    assert receipt["cached_campaign_path"] == str((train_root / "prepare_campaign.py").resolve())
    assert receipt["prep_root_in_sys_path"] is False
    assert receipt["qualification_sources"] > 20
    assert not list(train_root.rglob("__pycache__")) and not list(prep_root.rglob("__pycache__"))
    assert not any("private" in path.name.casefold() for path in tmp_path.rglob("*"))


def test_success_retains_wrapper_references_and_restores_modules_and_path(tmp_path: Path) -> None:
    sentinel = ModuleType("prepare_campaign")
    setattr(sentinel, "ORIGIN", "training")
    previous = sys.modules.get("prepare_campaign")
    previous_path = list(sys.path)
    sys.modules["prepare_campaign"] = sentinel
    (tmp_path / "prepare_campaign.py").write_text("ORIGIN = 'preparation'\n")
    helper = tmp_path / "helper.py"
    helper.write_text("import prepare_campaign as campaign\n")
    try:
        loaded = runner._load_module(helper, "_test_successful_isolated_preparer")
        assert loaded.campaign.ORIGIN == "preparation"
        assert Path(loaded.campaign.__file__).resolve() == (tmp_path / "prepare_campaign.py").resolve()
        assert sys.modules["prepare_campaign"] is sentinel
        assert sys.path == previous_path
    finally:
        if previous is None:
            sys.modules.pop("prepare_campaign", None)
        else:
            sys.modules["prepare_campaign"] = previous


def test_failure_restores_absent_and_existing_module_identities(tmp_path: Path) -> None:
    existing = ModuleType("prepare_campaign")
    prior_campaign = sys.modules.get("prepare_campaign")
    candidates_was_present = "freshness_preflight_candidates" in sys.modules
    prior_candidates = sys.modules.get("freshness_preflight_candidates")
    prior_path = list(sys.path)
    sys.modules["prepare_campaign"] = existing
    sys.modules["freshness_preflight_candidates"] = None  # type: ignore[assignment]
    (tmp_path / "prepare_campaign.py").write_text("VALUE = 'temporary'\n")
    (tmp_path / "freshness_preflight_candidates.py").write_text("VALUE = 'temporary'\n")
    helper = tmp_path / "broken.py"
    helper.write_text("import prepare_campaign\nimport freshness_preflight_candidates\nraise RuntimeError('stop')\n")
    try:
        with pytest.raises(RuntimeError, match="stop"):
            runner._load_module(helper, "_test_failing_isolated_preparer")
        assert sys.modules["prepare_campaign"] is existing
        assert "freshness_preflight_candidates" in sys.modules
        assert sys.modules["freshness_preflight_candidates"] is None
        assert sys.path == prior_path
    finally:
        if prior_campaign is None:
            sys.modules.pop("prepare_campaign", None)
        else:
            sys.modules["prepare_campaign"] = prior_campaign
        if candidates_was_present:
            sys.modules["freshness_preflight_candidates"] = prior_candidates  # type: ignore[assignment]
        else:
            sys.modules.pop("freshness_preflight_candidates", None)


def test_scientific_admission_order_and_runtime_source_name_are_preserved() -> None:
    source = inspect.getsource(runner.run)
    assert source.index("evidence = verify_preparation(") < source.index("capacity = verify_training_capacity(")
    assert runner.SCHEMA == "scale72-long-context-training-run/v9"
    assert "run_training_v9.py" in runner.RUNTIME_SOURCE_FILES
    assert "run_training_v8.py" not in runner.RUNTIME_SOURCE_FILES
    assert "run_training_v7.py" not in runner.RUNTIME_SOURCE_FILES
    assert runner.capacity_verifier.__name__ == "verify_training_capacity_v4"
    assert runner.torch.cuda.is_initialized() is False


def _groups(count: int) -> list[list[dict[str, object]]]:
    return [[{"base_id": f"base-{index}", "context_name": "a"}] for index in range(count)]


def test_train_selects_first_eight_only_after_validating_all_64() -> None:
    groups = _groups(64)
    selected, receipt = runner.select_update_groups(groups, mode="train")
    assert selected == groups[:8]
    assert receipt["policy"] == "first_8_of_64_in_prepared_file_order"
    assert receipt["available_prepared_bases"] == 64
    assert receipt["effective_updates"] == 8
    assert receipt["unused_prepared_bases"] == 56
    assert receipt["selected_base_id_sha256"] == [
        runner.hashlib.sha256(f"base-{index}".encode()).hexdigest() for index in range(8)
    ]
    assert receipt["prepared_base_order_sha256"] != receipt["selected_base_order_sha256"]


@pytest.mark.parametrize("count", [8, 63, 65])
def test_train_rejects_any_prepared_base_count_other_than_64(count: int) -> None:
    with pytest.raises(ValueError, match="exactly 64 prepared fresh bases"):
        runner.select_update_groups(_groups(count), mode="train")


def test_smoke_remains_one_update_and_records_available_bases() -> None:
    groups = _groups(2)
    selected, receipt = runner.select_update_groups(groups, mode="smoke")
    assert selected == groups[:1]
    assert receipt["policy"] == "first_1_in_prepared_file_order"
    assert receipt["effective_updates"] == 1
    assert receipt["available_prepared_bases"] == 2
    assert receipt["unused_prepared_bases"] == 1
