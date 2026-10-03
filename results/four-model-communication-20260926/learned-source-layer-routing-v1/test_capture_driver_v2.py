from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("routing_source_driver", HERE / "capture_driver_v2.py")
assert SPEC is not None and SPEC.loader is not None
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def binding(path):
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": driver.sha(path)}


def setup_protocol(tmp_path, monkeypatch):
    prepared = json.loads((HERE / "prepared-v4.json").read_text())
    review = tmp_path / "data-review.json"
    review.write_text(json.dumps({"verdict": "APPROVE_DATA_AND_CAPTURE",
        "prepared_sha256": prepared["prepared_sha256"],
        "prepared_file_sha256": driver.sha(HERE / "prepared-v4.json"), "quality_certified": False}))
    base_file = tmp_path / "base.json"
    base_file.write_text("{}")
    base = {key:binding(base_file) for key in driver.BASE}
    monkeypatch.setattr(driver, "BASE", base)
    code = {key:binding(HERE / "capture_driver_v2.py") for key in driver.CODE_KEYS}
    code["routing_capture"] = binding(HERE / "routing_capture.py")
    p = {"schema": driver.SCHEMA, "output": str(driver.ROOT / "capture-v2"),
         "case_count":64, "capture_count":128, "raw_source_bytes":driver.RAW_BYTES,
         "storage":driver.STORAGE, "timeout_seconds":1800, "seed":2026093001,
         "quality_certified":False, "training_allowed":False, "recipient_model_allowed":False,
         "base":base,"code":code,"inputs":{
             "prepared":binding(HERE / "prepared-v4.json"),
             "corpus":binding(HERE / "corpus-v4.json"),
             "audit":binding(HERE / "corpus-audit-v4.json"),
             "corpus_review":binding(review), "capture_plan":binding(HERE / "PLAN-DRAFT.md")}}
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(p))
    return p, path


def test_real_candidate_geometry_and_hash_lineage_validate(tmp_path, monkeypatch):
    p, path = setup_protocol(tmp_path, monkeypatch)
    assert driver.validate(path) == p


@pytest.mark.parametrize("mutation", ("count", "raw", "recipient", "review", "hash"))
def test_scope_and_stale_review_fail_closed(tmp_path, monkeypatch, mutation):
    p, path = setup_protocol(tmp_path, monkeypatch)
    p = deepcopy(p)
    if mutation == "count":
        p["capture_count"] = 64
    if mutation == "raw":
        p["raw_source_bytes"] -= 1
    if mutation == "recipient":
        p["recipient_model_allowed"] = True
    if mutation == "review":
        v = Path(p["inputs"]["corpus_review"]["path"])
        value = json.loads(v.read_text())
        value["prepared_sha256"] = "0" * 64
        v.write_text(json.dumps(value))
        p["inputs"]["corpus_review"] = binding(v)
    if mutation == "hash":
        p["inputs"]["prepared"]["sha256"] = "0" * 64
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError):
        driver.validate(path)


def test_disk_gate_precedes_work(tmp_path, monkeypatch):
    monkeypatch.setattr(driver.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError, match="disk admission failed"):
        driver.storage_admission({"storage":driver.STORAGE}, tmp_path / "out")


def test_disk_admission_includes_full_corpus_and_separate_spool_allowance(tmp_path, monkeypatch):
    required = 55_847_485_440
    monkeypatch.setattr(driver.shutil, "disk_usage", lambda _: SimpleNamespace(free=required-1))
    with pytest.raises(RuntimeError, match="disk admission failed"):
        driver.storage_admission({"storage":driver.STORAGE}, tmp_path / "out")
    monkeypatch.setattr(driver.shutil, "disk_usage", lambda _: SimpleNamespace(free=required))
    assert driver.storage_admission({"storage":driver.STORAGE}, tmp_path / "out")["required_bytes"] == required


def test_capture_failure_and_cleanup_failure_preserved(tmp_path):
    def fail_load(_):
        raise RuntimeError("primary model load failure")

    def fail_cleanup(*args, **kwargs):
        raise RuntimeError("cleanup failure")

    device = SimpleNamespace(configure_torch=lambda _: {}, cleanup=fail_cleanup)
    original = SimpleNamespace(load_frozen_core=fail_load)
    with pytest.raises(RuntimeError, match="primary model load failure.*cleanup also failed.*cleanup failure"):
        driver.capture_run({}, {}, original, device, tmp_path)


def test_successful_cleanup_does_not_mask_primary_failure(tmp_path):
    def fail_load(_):
        raise RuntimeError("original failure")

    device = SimpleNamespace(configure_torch=lambda _: {}, cleanup=lambda *a,**k: {
        "allocated_after_cublas_clear":0,"reserved_after_cleanup":0})
    original = SimpleNamespace(load_frozen_core=fail_load)
    with pytest.raises(RuntimeError, match="^original failure$"):
        driver.capture_run({}, {}, original, device, tmp_path)


def test_explicit_runtime_stage_closure_accepts_only_matching_legacy_alias(tmp_path):
    path = tmp_path / "stages.py"
    path.write_text("# frozen helper")
    record = binding(path)
    plan = {"bindings":{"runtime_stages.py":{key:record[key] for key in ("path", "sha256")}}}
    protocol = {"code":{"runtime_stages":record}}
    driver.validate_runtime_stage_binding(protocol, plan)
    for field in ("path", "sha256"):
        wrong = deepcopy(plan)
        wrong["bindings"]["runtime_stages.py"][field] += "bad"
        with pytest.raises(ValueError, match="alias changed"):
            driver.validate_runtime_stage_binding(protocol, wrong)
    path.write_text("# modified")
    with pytest.raises(ValueError, match="bound file changed"):
        driver.validate_runtime_stage_binding(protocol, plan)
