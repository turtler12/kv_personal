from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def fixture():
    spec = importlib.util.spec_from_file_location("native_purpose_recovery", ROOT / "collect_evaluation.py")
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    prefix, continuation = [91, 92, 93], list(range(65))
    consumed, targets = prefix + continuation[:-1], continuation[1:]
    target = {"prefix_ids": {"count": 3, "sha256": m.canonical(prefix)}, "continuation_ids": {"sha256": m.canonical(continuation)}, "target_ids": {"sha256": m.canonical(targets)}}
    native = {"target_ids_sha256": target["target_ids"]["sha256"], "file": {"path": "/native.pt"},
              "execution_proof": {"consumed_input_ids": consumed, "target_ids": targets, "input_ids_sha256": m.canonical([consumed]), "target_ids_sha256": m.canonical([targets]), "execution_kind": "native_full"},
              "trace": [{"input_ids_sha256": m.canonical([consumed]), "model_id": "granite", "model_artifacts_sha256": "artifact", "process_id": 7, "purpose": "frozen_native_full", "cache_present": False, "used_native_prefix": True}]}
    evidence = {"frozen_native_reference": native["file"],
                "suffix_proof": {"consumed_input_ids": continuation[:-1], "target_ids": targets, "input_ids_sha256": m.canonical([continuation[:-1]]), "target_ids_sha256": m.canonical([targets])},
                "suffix_trace": [{"input_ids_sha256": m.canonical([continuation[:-1]]), "process_id": 7, "model_id": "granite", "model_artifacts_sha256": "artifact", "purpose": "native_cached", "cache_present": True, "prefix_tokens_forwarded": 0, "used_native_prefix": False}],
                "prefix_proof": {"consumed_input_ids": prefix, "input_tokens": 3, "resulting_cache_tokens": 3, "input_ids_sha256": m.canonical([prefix])},
                "prefix_trace": [{"process_id": 7, "model_id": "granite", "model_artifacts_sha256": "artifact", "purpose": "native_prefix", "cache_present": False, "used_native_prefix": True, "generated_native_prefix": True, "input_ids_sha256": m.canonical([prefix])}]}
    return m, native, {"arms": {"native_cached": {"evidence": evidence}}}, {"render_checks": {"granite": target}}


def test_dev_and_bound_historical_train_purpose_are_distinct():
    m, native, measured, case = fixture()
    m.validate_token_proofs(native, measured, case, launch_pid=7, target_artifact="artifact")
    native["trace"][0].update(process_id=3, purpose="frozen_train_native_full")
    m.validate_token_proofs(native, measured, case, launch_pid=7, target_artifact="artifact", native_launch_pid=3)
    with pytest.raises(ValueError, match="native token"):
        m.validate_token_proofs(native, measured, case, launch_pid=7, target_artifact="artifact")
    native["trace"][0]["purpose"] = "frozen_native_full"
    with pytest.raises(ValueError, match="native token"):
        m.validate_token_proofs(native, measured, case, launch_pid=7, target_artifact="artifact", native_launch_pid=3)


@pytest.mark.parametrize("tamper", ["target", "source_prefix", "pid", "purpose", "artifact"])
def test_historical_recovery_keeps_token_and_provenance_guards(tamper):
    m, native, measured, case = fixture()
    native = deepcopy(native)
    native["trace"][0].update(process_id=3, purpose="frozen_train_native_full")
    if tamper == "target":
        native["execution_proof"]["target_ids"][0] += 1
    elif tamper == "source_prefix":
        native["execution_proof"]["consumed_input_ids"][0] += 1
    elif tamper == "pid":
        native["trace"][0]["process_id"] = 99
    elif tamper == "purpose":
        native["trace"][0]["purpose"] = "arbitrary"
    else:
        native["trace"][0]["model_artifacts_sha256"] = "other"
    with pytest.raises(ValueError, match="native token"):
        m.validate_token_proofs(native, measured, case, launch_pid=7, target_artifact="artifact", native_launch_pid=3)


@pytest.mark.parametrize("tamper", ["missing", "wrong", "same_schema_mutation", "symlink"])
def test_recovery_requires_exact_preserved_failure(tmp_path, monkeypatch, tamper):
    m, *_ = fixture()
    monkeypatch.setattr(m, "ROOT", tmp_path)
    path = tmp_path / "evaluation-collector-error-v1.json"
    original = ROOT.parent / path.name
    if tamper == "wrong":
        path.write_text("{}")
    elif tamper == "same_schema_mutation":
        obj = json.loads(original.read_bytes())
        obj["returncode"] = 2
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    elif tamper == "symlink":
        path.symlink_to(original)
    with pytest.raises((ValueError, OSError)):
        m.recovery_lineage()


def test_recovery_binds_exact_failure_and_self():
    m, *_ = fixture()
    value = m.recovery_lineage()
    assert value["original_failure"]["sha256"] == m.ORIGINAL_ERROR_SHA256
    assert value["original_collector_sha256"] == m.ORIGINAL_COLLECTOR_SHA256
    assert m.__file__ is not None
    assert value["recovery_collector"]["sha256"] == m.sha256(Path(m.__file__))
