"""Progress retrieval cannot leak private training inputs or failure text."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def module():
    path = Path(__file__).with_name("inspect_hardest_record_color_v1.py")
    spec = importlib.util.spec_from_file_location("hardest_inspection_tested", path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_realistic_progress_drops_all_identity_and_extra_fields():
    value = module()
    event = {"step": 3, "assigned_length": 8192, "case_id": "SECRET_CASE", "base_id": "SECRET_BASE",
             "context_ids": ["SECRET_CONTEXT"], "prefix": "SECRET_PREFIX", "unexpected": "SECRET_OTHER",
             "metrics": {"loss": 0.7, "eligible_questions": 32},
             "cuda_peak_memory": {"0": {"allocated": 1024}}}
    safe = value.safe_progress(json.dumps(event))
    assert safe["step"] == 3 and safe["metrics"]["eligible_questions"] == 32
    assert "SECRET" not in json.dumps(safe)


@pytest.mark.parametrize("line", ['{"step":', '{"step":3,"metrics":'])
def test_partial_last_event_is_not_progress(line):
    assert module().safe_progress(line) is None


@pytest.mark.parametrize("bad", [{"base_id": "SECRET"}, {"color": "SECRET"}, {"loss": float("nan")}])
def test_non_numeric_or_private_metric_refused(bad):
    with pytest.raises(ValueError):
        module().safe_progress(json.dumps({"step": 1, "metrics": bad}))


@pytest.mark.parametrize("step", [0, 129, True, "1"])
def test_invalid_progress_step_refused(step):
    with pytest.raises(ValueError):
        module().safe_progress(json.dumps({"step": step}))


def test_collector_keeps_failure_and_log_contents_remote(tmp_path):
    value = module()
    private = "SECRET_DATASET_TEXT"
    (tmp_path / f"{value.CANDIDATE}-FAILED.json").write_text(json.dumps(
        {"status": "failed", "stage": "train", "error": private, "traceback": private}))
    (tmp_path / f"{value.CANDIDATE}-train.log").write_text(private)
    result = value.collect(tmp_path)
    assert private not in json.dumps(result)
    assert result["states"][f"{value.CANDIDATE}-FAILED.json"]["has_error"] is True
    assert result["logs"][f"{value.CANDIDATE}-train.log"]["bytes"] == len(private)
    assert result["files"] == {}


def test_private_metadata_is_refused_before_remote_bundle(tmp_path):
    value = module()
    path = tmp_path / value.CANDIDATE / "smoke/result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"case_id": "SECRET"}))
    with pytest.raises(ValueError, match="private"):
        value.collect(tmp_path)


@pytest.mark.parametrize("key,payload", [("colors", ["red", "blue"]), ("question", "SECRET question"),
                                      ("id", "SECRET id"), ("negative_token_ids", [1, 2]),
                                      ("candidate_token_ids", [1, 2]), ("source_text", "SECRET text")])
def test_private_field_families_refused(key, payload):
    with pytest.raises(ValueError, match="private"):
        module().private_free({"nested": {key: payload}})


def test_numeric_counts_and_public_eos_ids_remain_metadata():
    module().private_free({"questions": 4096, "unique_base_ids": 128, "eos_token_id": 151643,
                           "context_id_sha256": ["a" * 64]})


def test_hash_only_metadata_allowed_and_remote_script_compiles(tmp_path):
    value = module()
    path = tmp_path / value.CANDIDATE / "smoke/result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"case_id_sha256": "a" * 64, "metrics": {"loss": 1.0}}))
    assert len(value.collect(tmp_path)["files"]) == 1
    compile(value.remote_script(), "remote-inspect", "exec")
