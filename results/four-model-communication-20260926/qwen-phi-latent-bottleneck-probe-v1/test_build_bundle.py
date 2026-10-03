from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load(name: str, filename: str | None = None):
    spec = importlib.util.spec_from_file_location(name, HERE / ((filename or name) + ".py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_bundle_has_real_replayable_bindings():
    builder = load("build_bundle")
    manifest = builder.build()
    assert len(manifest["files"]) == len(builder.SOURCES) + 1
    for record in manifest["files"].values():
        path = HERE / "upload-v1" / Path(record["path"]).name
        assert path.stat().st_size == record["bytes"]
        assert builder.sha(path) == record["sha256"]
    protocol = json.loads((HERE / "protocol-gh200-v1.json").read_text())
    assert protocol["inputs"]["cases"]["sha256"] == "25418e12fe9db85542dee547f19d6cdc8f5b75ce8e1797821db2af8d3c68fa6d"
    assert protocol["inputs"]["sample_manifest"]["sha256"] == "5f1cc87c8c2f3e2916c1152424185cf8ae9a27cfb39f1b8d8b1553853aa13602"
    assert protocol["inputs"]["endpoint_record"]["sha256"] == "bb632c20226578310ce8e536bdb1a8a0de55cf8ab0a1e9a60e63debd4f32f58d"
    first = builder.sha(HERE / "code-config-data-v1.tar.gz")
    builder.build()
    assert builder.sha(HERE / "code-config-data-v1.tar.gz") == first


def test_validate_only_does_not_import_torch(monkeypatch):
    builder = load("build_bundle_validate", "build_bundle")
    builder.build()
    driver = load("multi_source_probe")
    protocol_path = HERE / "protocol-gh200-v1.json"
    protocol = json.loads(protocol_path.read_text())
    # Translate staged remote bindings to their byte-identical local files.
    for group in ("code", "inputs"):
        for value in protocol[group].values():
            value["path"] = str(HERE / "upload-v1" / Path(value["path"]).name)
    local = HERE / "protocol-local-test.json"
    local.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    try:
        driver.validate_protocol(protocol, local, driver.digest(local))
        assert "torch" not in driver.__dict__
    finally:
        local.unlink(missing_ok=True)


def test_rotation_preserves_anchor_and_stays_within_documents():
    driver = load("multi_source_probe_rotation", "multi_source_probe")
    import torch

    primary = torch.arange(16).reshape(16, 1)
    anchor = torch.arange(100, 116).reshape(16, 1)
    companion = torch.arange(200, 216).reshape(16, 1)
    rotated = driver._rotate_nonanchor([primary, anchor, companion], 8, torch)
    assert torch.equal(rotated[1], anchor)
    assert rotated[0][:8, 0].tolist() == [1, 2, 3, 4, 5, 6, 7, 0]
    assert rotated[0][8:, 0].tolist() == [9, 10, 11, 12, 13, 14, 15, 8]
    assert rotated[2][:8, 0].tolist() == [201, 202, 203, 204, 205, 206, 207, 200]


def test_resource_rejects_foreign_or_missing_protected(monkeypatch):
    driver = load("multi_source_probe_resource", "multi_source_probe")

    class Cuda:
        @staticmethod
        def memory_allocated():
            return 1

        @staticmethod
        def memory_reserved():
            return 2

        @staticmethod
        def max_memory_reserved():
            return 3

    class Torch:
        cuda = Cuda()

    protocol = {"cuda": {"gpu_uuid": "gpu", "protected_pid": 25085,
                         "process_ceiling_bytes": 10**12, "allocator_limit_bytes": 10**12,
                         "host_rss_ceiling_bytes": 10**12}}
    monkeypatch.setattr(driver.os, "getpid", lambda: 42)
    monkeypatch.setattr(driver.Path, "read_text", lambda _self: "VmRSS: 1 kB\n")
    monkeypatch.setattr(driver, "_gpu_rows", lambda: [
        {"gpu_uuid": "gpu", "pid": 25085, "memory_mib": 1},
        {"gpu_uuid": "gpu", "pid": 42, "memory_mib": 2},
        {"gpu_uuid": "gpu", "pid": 99, "memory_mib": 3},
    ])
    import pytest
    with pytest.raises(RuntimeError, match="owner isolation"):
        driver._resource(protocol, Torch(), "foreign")
    monkeypatch.setattr(driver, "_gpu_rows", lambda: [
        {"gpu_uuid": "gpu", "pid": 42, "memory_mib": 2},
    ])
    with pytest.raises(RuntimeError, match="owner isolation"):
        driver._resource(protocol, Torch(), "missing")


def test_score_layer_emits_rotation_and_fit_mean_controls(monkeypatch):
    driver = load("multi_source_probe_score", "multi_source_probe")
    import torch

    cases = ([{"audit_split": "fit"}] * 2 + [{"audit_split": "selection"}] * 2)
    calls = []

    def fake_rows(_extracts, indices, _layer, _extraction, _torch):
        count = len(indices) * 8
        blocks = [torch.arange(count, dtype=torch.float32).reshape(count, 1),
                  torch.ones(count, 1)]
        return blocks, torch.ones(count, 2), torch.arange(count * 4,
            dtype=torch.float32).reshape(count, 4) + 1, [torch.ones(count, 2)]

    class Projection:
        def __getitem__(self, _value):
            return self

        def to(self, _device):
            return self

    class Math:
        @staticmethod
        def fit_evaluate_kv(fit_blocks, eval_blocks, _fit_target, _eval_target,
                            _torch, **kwargs):
            calls.append((fit_blocks, eval_blocks, kwargs))
            return {"ok": True}

    monkeypatch.setattr(driver, "_rows", fake_rows)
    result = driver._score_layer([], cases, 0, {"fit"}, "selection", torch,
                                 object(), Math(), Projection())
    assert set(result) == {"latent", "uncompressed", "anchor", "projected",
                           "within_document_rotation", "geometry_moment_uncompressed",
                           "fit_mean_control"}
    # The fifth numerical call is the production rotation arm.
    rotated_fit, rotated_eval, _ = calls[4]
    assert torch.equal(rotated_fit[1], torch.ones(16, 1))
    assert rotated_fit[0][:8, 0].tolist() == [1, 2, 3, 4, 5, 6, 7, 0]
    assert rotated_eval[0][:8, 0].tolist() == [1, 2, 3, 4, 5, 6, 7, 0]
    assert result["fit_mean_control"]["k"]["pooled_r2"] == 0.0
