from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import hashlib

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("train_fit_collector", HERE / "collect_train_fit.py")
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


def test_remote_validator_helpers_execute_before_filesystem_access(tmp_path: Path) -> None:
    prefix = collector.REMOTE_CHECK.split("for name,want in installed.items():", 1)[0]
    script = prefix + "\nassert same_content({'bytes':1,'sha256':'a'*64},{'bytes':1,'sha256':'a'*64})\nsignal.alarm(0)\nprint('PREHASH_HELPERS_OK')\n"
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), "{}"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "PREHASH_HELPERS_OK"


def test_remote_validator_imports_staged_train_fit_driver_and_calls_validation(
    tmp_path: Path,
) -> None:
    code = tmp_path / "code-v1"
    code.mkdir()
    driver = code / "train_fit_phase.py"
    marker = tmp_path / "validated"
    driver.write_text(
        "def validate_config(config,path,claimed):\n"
        f" open({str(marker)!r},'x').write(claimed + ':' + str(config))\n"
    )
    protocol = code / "protocol-gh200-v1.json"
    protocol.write_text("{}")
    installed = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (driver, protocol)
    }
    prefix = collector.REMOTE_CHECK.split("def verify_metadata_bindings", 1)[0]
    script = prefix + "\nsignal.alarm(0)\nprint('STAGED_DRIVER_OK')\n"
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), json.dumps(installed)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "STAGED_DRIVER_OK"
    assert marker.read_text().startswith(hashlib.sha256(protocol.read_bytes()).hexdigest())
    assert not (code / "eval_phase.py").exists()


def test_remote_validator_compiles_and_has_one_hash_boundary() -> None:
    compile(collector.REMOTE_CHECK, "<train-fit-remote-check>", "exec")
    marker = "# Prehash physical inventory: no tensor hash has occurred above."
    assert collector.REMOTE_CHECK.count(marker) == 1
    before, after = collector.REMOTE_CHECK.split(marker)
    assert "bind(native_path)" not in before
    assert "observed_binding=bind(native_path)" in after
    assert "historical_source_files_rehashed':0" in after
    assert "historical_checkpoint_files_rehashed':0" in after


def test_checkpoint_inventory_uses_set_not_json_key_order() -> None:
    source = collector.REMOTE_CHECK
    assert "set(checkpoint.get('before',{}))!=names" in source
    assert "list(checkpoint.get('before',{}))" not in source
    names = {
        "current_endpoint_00576_checkpoint",
        "extended_endpoint_01536_checkpoint",
        "seeded_untrained_checkpoint",
    }
    serialized = json.dumps({name: {} for name in reversed(sorted(names))}, sort_keys=True)
    assert set(json.loads(serialized)) == names


def test_train_fit_measurement_extension_is_required() -> None:
    source = collector.REMOTE_CHECK
    for required in (
        "row.get('scope')!='training_fit_diagnostic'",
        "'granite_prefix_quantile_stratum'",
        "row.get('selection')!=selected",
        "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED",
    ):
        assert required in source


def test_native_and_historical_stat_closures() -> None:
    stat = {"path": "/x", "bytes": 4, "device": 1, "inode": 2, "mtime_ns": 3}
    declared = {"path": "/x", "bytes": 4, "sha256": "a" * 64}
    assert collector.validate_native_stat_closure(stat, stat, declared, declared) == stat
    assert collector.validate_historical_stat_closure(stat, stat, stat) == stat
    changed = {**stat, "inode": 9}
    with pytest.raises(ValueError, match="identity changed"):
        collector.validate_native_stat_closure(stat, changed, declared, declared)
    with pytest.raises(ValueError, match="identity changed"):
        collector.validate_historical_stat_closure(stat, changed, stat)


def test_collector_paths_are_once_only_and_metadata_only() -> None:
    source = (HERE / "collect_train_fit.py").read_text()
    assert 'ROOT / "retrieved-train-fit-v1"' in source
    assert 'ROOT / "train-fit-physical-closure-v1.json"' in source
    assert 'ROOT / "train-fit-collector-error-v1.json"' in source
    assert 'with receipt_path.open("x")' in source
    assert 'any(Path(name).suffix == ".pt" for name in transported)' in source
