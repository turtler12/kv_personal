"""Exercise the actual staged driver with CPU tensors and fake model capture."""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

import audit_driver as driver
import layer_metrics as metrics
import roster_runtime as roster


def cases() -> list[dict]:
    return [{"case_id": f"c{i:03d}", "article_sha256": f"a{i:03d}",
             "audit_split": "fit" if i < 32 else "selection" if i < 64 else "validation",
             "cka_positions": list(range(128)), "probe_positions": list(range(0, 128, 16)),
             "raw_case": {"study_split": "training", "split": "train"}}
            for i in range(128)]


@pytest.mark.parametrize("mutate", [
    lambda rows: rows[64].update(article_sha256=rows[0]["article_sha256"]),
    lambda rows: rows[64].update(audit_split="fit"),
    lambda rows: rows[0]["raw_case"].update(study_split="dev"),
    lambda rows: rows[0].update(probe_positions=[0] * 8),
    lambda rows: rows[0].update(cka_positions=[0] * 128),
])
def test_split_and_position_guards(mutate):
    rows = cases()
    driver.validate_splits(rows)
    mutate(rows)
    with pytest.raises(ValueError):
        driver.validate_splits(rows)


@pytest.mark.parametrize("constant_key", [False, True])
def test_actual_driver_freezes_before_outer_capture_and_refits_train_only(tmp_path, monkeypatch, constant_key):
    rows = cases()
    torch.set_num_threads(2)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=1))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(driver, "resources", lambda *_: {})
    monkeypatch.setattr(roster, "NativeRuntime", lambda *_: SimpleNamespace(model=object()))
    monkeypatch.setattr(roster, "parameter_manifest", lambda *_: {"immutable": True, "finite": True})
    monkeypatch.setattr(roster, "_final_cleanup", lambda *_: {"strict_zero": True})
    # The production comparison indices specify CUDA; keep the mathematical
    # CPU replay otherwise identical and exercise its actual control flow.
    original_tensor, original_arange = torch.tensor, torch.arange
    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return original_tensor(*args, **kwargs)
    def cpu_arange(*args, **kwargs):
        kwargs.pop("device", None)
        return original_arange(*args, **kwargs)
    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch, "arange", cpu_arange)
    seen: list[str] = []
    def capture(_runtime, case, _torch):
        if case["audit_split"] == "validation":
            frozen = json.loads((tmp_path / "FROZEN-MAPPINGS.json").read_text())
            assert frozen["validation_not_read"] is True
            assert frozen["selection_case_ids"] == [f"c{i:03d}" for i in range(32, 64)]
        else:
            assert not (tmp_path / "FROZEN-MAPPINGS.json").exists()
        i = int(case["case_id"][1:])
        gen = torch.Generator().manual_seed(i)
        source = torch.randn(2, 128, 4, generator=gen)
        # Constant tag survives into the fit-call spy, without zero-variance K/V.
        source[:, :, 0] = i
        target = source[[1, 0]].clone()
        if constant_key:
            target[0, :, :2] = 0
        seen.append(case["case_id"])
        return source, target, {"positions": list(range(128)), "case_id": case["case_id"]}
    monkeypatch.setattr(driver, "capture_case", capture)
    calls = []
    original_probe = metrics.evaluate_centered_kernel_ridge_with_mask
    def probe(policy, xe, ye, module, **kwargs):
        xf = policy.fitted.source_fit
        fit_tags = sorted(set(xf[0, :, 0].tolist()))
        eval_tags = sorted(set(xe[0, :, 0].tolist()))
        calls.append((fit_tags, eval_tags))
        return original_probe(policy, xe, ye, module, **kwargs)
    monkeypatch.setattr(metrics, "evaluate_centered_kernel_ridge_with_mask", probe)
    edge = {"cases": rows, "target_alias": "fake", "target_model_spec": {},
            "source_layers": 2, "target_layers": 2, "fixed_source_layer_map": [0, 1]}
    protocol = {"edge": "fake_to_fake", "allocator_limit_bytes": 1}
    driver.run_audit(protocol, edge, tmp_path)
    assert seen == [c["case_id"] for c in rows]
    assert calls == [(list(range(32)), list(range(32, 64))),
                     (list(range(64)), list(range(64, 128)))]
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["baseline"]["strategy"] == "normalized_depth"
    assert result["baseline"]["train_documents"] == 0
    assert result["primary"] == "primary_monotone"
    assert result["channel_policy"]["fit_channel_defined"]["k"] == [not constant_key, True]
    if constant_key:
        for row in result["outer_probe"]["k_r2"]:
            assert row[0] is None
        assert result["comparisons"]["primary_monotone"]["k"]["undefined_target_layers"] == [0]
        assert result["comparisons"]["primary_monotone"]["k"]["mapped_squared_error_by_layer"][0] == 0
    assert all(result[key] is False for key in driver.FLAGS)
    assert len(list((tmp_path / "samples").glob("*.pt"))) == 128


def test_bound_file_rejects_drift(tmp_path: Path):
    path = tmp_path / "input.json"
    path.write_text("{}")
    record = {"path": str(path), "bytes": 2, "sha256": driver.digest(path)}
    assert driver.check(record) == path
    changed = copy.deepcopy(record)
    path.write_text("[]")
    with pytest.raises(ValueError, match="bound file mismatch"):
        driver.check(changed)


@pytest.mark.parametrize("failure_stage", ["constructor", "capture"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failure_releases_traceback_tensors_and_preserves_primary(
        tmp_path, monkeypatch, failure_stage, cleanup_fails):
    refs = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=1))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    def fail():
        tensor = torch.zeros(16)
        refs.append(weakref.ref(tensor))
        raise ValueError("primary sentinel")
    class Runtime:
        def __init__(self, *_):
            if failure_stage == "constructor":
                fail()
            self.model = object()
    monkeypatch.setattr(roster, "NativeRuntime", Runtime)
    monkeypatch.setattr(roster, "parameter_manifest", lambda *_: {"finite": True})
    monkeypatch.setattr(driver, "capture_case", lambda *_: fail())
    def cleanup(*_):
        gc.collect()
        assert len(refs) == 1 and refs[0]() is None
        if cleanup_fails:
            raise RuntimeError("cleanup sentinel")
        return {"strict_zero": True}
    monkeypatch.setattr(roster, "_final_cleanup", cleanup)
    edge = {"cases": cases(), "target_alias": "fake", "target_model_spec": {}}
    with pytest.raises(RuntimeError, match="primary sentinel"):
        driver.run_audit({"allocator_limit_bytes": 1}, edge, tmp_path)
    assert "primary sentinel" in json.loads((tmp_path / "primary-error.json").read_text())["error"]
    assert (tmp_path / "cleanup-error.json").exists() == cleanup_fails


@pytest.mark.parametrize("finite", [False, None, "true"])
def test_nonfinite_manifest_stops_before_any_capture(tmp_path, monkeypatch, finite):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=1))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(roster, "NativeRuntime", lambda *_: SimpleNamespace(model=object()))
    monkeypatch.setattr(roster, "parameter_manifest", lambda *_: {"finite": finite})
    monkeypatch.setattr(roster, "_final_cleanup", lambda *_: {"strict_zero": True})
    monkeypatch.setattr(driver, "capture_case", lambda *_: pytest.fail("capture after nonfinite manifest"))
    edge = {"cases": cases(), "target_alias": "fake", "target_model_spec": {}}
    with pytest.raises(RuntimeError, match="parameters are not finite"):
        driver.run_audit({"allocator_limit_bytes": 1}, edge, tmp_path)


def test_metric_failure_retains_bound_capture_before_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=1))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(roster, "NativeRuntime", lambda *_: SimpleNamespace(model=object()))
    monkeypatch.setattr(roster, "parameter_manifest", lambda *_: {"finite": True})
    monkeypatch.setattr(roster, "_final_cleanup", lambda *_: {"strict_zero": True})
    source = torch.randn(2, 128, 4)
    target = torch.randn(3, 128, 6)
    meta = {"positions": list(range(128)), "case_id": "c000", "native_prefill_proof": {"valid": True}}
    monkeypatch.setattr(driver, "capture_case", lambda *_: (source, target, meta.copy()))
    def metric_failure(*_):
        saved_meta = json.loads((tmp_path / "c000-capture.json").read_text())
        sample_path = Path(saved_meta["samples"]["path"])
        assert driver.digest(sample_path) == saved_meta["samples"]["sha256"]
        saved = torch.load(sample_path, weights_only=True)
        assert torch.equal(saved["source"], source)
        assert torch.equal(saved["target"], target)
        assert saved_meta["native_prefill_proof"] == {"valid": True}
        raise ValueError("undefined metric sentinel")
    monkeypatch.setattr(driver, "cka_scores", metric_failure)
    edge = {"cases": cases(), "target_alias": "fake", "target_model_spec": {}}
    with pytest.raises(RuntimeError, match="undefined metric sentinel"):
        driver.run_audit({"allocator_limit_bytes": 1}, edge, tmp_path)
    assert not (tmp_path / "c000.json").exists()
    assert not (tmp_path / "FROZEN-MAPPINGS.json").exists()
    assert json.loads((tmp_path / "cleanup.json").read_text())["strict_zero"]
