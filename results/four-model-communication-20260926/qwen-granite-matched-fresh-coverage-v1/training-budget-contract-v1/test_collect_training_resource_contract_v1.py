"""Actual builder path-domain regression and unchanged transport/publication checks."""

from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect_training_resource_contract_v1 as adapter  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "training_collector_fixtures", HERE / "test_collect_training.py"
)
assert spec and spec.loader
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


def stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, str], list[str]]:
    # Match the actual builder contract: bindings are REMOTE; stage is local.
    (tmp_path / "collector-local-preflight-failure-v1.json").write_bytes(
        (HERE / "collector-local-preflight-failure-v1.json").read_bytes()
    )
    for name in (
        "training-collector-error-v1.json",
        "optimizer-contract-diagnostic-v1.json",
    ):
        (tmp_path / name).write_bytes((HERE / name).read_bytes())
    for name in (
        "training-collector-optimizer-contract-error-v1.json",
        "resource-contract-diagnostic-v1.json",
    ):
        (tmp_path / name).write_bytes((HERE / name).read_bytes())
    remote = Path("/remote/training-v1")
    local = tmp_path / "upload-v1"
    local.mkdir()
    files: dict[str, Any] = {}
    for name in adapter.EXPECTED_INSTALL_NAMES:
        raw = (
            adapter.ORIGINAL.read_bytes()
            if name == "collect_training.py"
            else name.encode()
        )
        (local / name).write_bytes(raw)
        files[name] = {
            "path": str(remote / "code-v1" / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(remote / "code-v1"),
        "contains_tensors": False,
        "files": files,
    }
    (tmp_path / "upload-manifest-v1.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(adapter, "ROOT", tmp_path)
    monkeypatch.setattr(adapter.operate, "REMOTE", remote)
    calls: list[str] = []
    installed = {n: b["sha256"] for n, b in files.items()}
    response, _ = fixtures._remote_payload(remote, installed)

    def run(host: str, source: str, arguments: list[str], timeout: int) -> Any:
        assert host == "gh200" and timeout == 600
        assert source == adapter.REMOTE_CHECK
        assert arguments == [str(remote), json.dumps(installed)]
        calls.append("remote")
        return SimpleNamespace(stdout=response.decode())

    monkeypatch.setattr(
        adapter.operate, "transport", lambda: SimpleNamespace(_remote_python=run)
    )
    return installed, calls


def test_actual_remote_manifest_local_stage_and_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, calls = stage(tmp_path, monkeypatch)
    adapter.main()
    assert calls == ["remote"]
    receipt = json.loads((tmp_path / "training-physical-closure-v1.json").read_text())
    assert receipt["collector_sha256"] == adapter.PIN
    assert receipt["new_endpoint_files_rehashed"] == 1
    assert receipt["historical_checkpoint_files_rehashed"] == 0
    assert receipt["source_files_rehashed"] == 0
    assert (
        receipt["local_stage_adapter"]["sha256"]
        == hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest()
    )
    assert len(list((tmp_path / "retrieved-training-v1").rglob("*.*"))) == 25
    with pytest.raises(FileExistsError):
        adapter.main()
    assert calls == ["remote"]


@pytest.mark.parametrize(
    "mutation", ["remote_path", "stage_symlink", "member_symlink", "member_changed"]
)
def test_pretransport_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    _, calls = stage(tmp_path, monkeypatch)
    manifest_path = tmp_path / "upload-manifest-v1.json"
    if mutation == "remote_path":
        m = json.loads(manifest_path.read_text())
        m["files"]["PLAN.md"]["path"] = str(tmp_path / "upload-v1/PLAN.md")
        manifest_path.write_text(json.dumps(m))
    elif mutation == "stage_symlink":
        (tmp_path / "upload-v1").rename(tmp_path / "other")
        (tmp_path / "upload-v1").symlink_to(tmp_path / "other")
    elif mutation == "member_symlink":
        p = tmp_path / "upload-v1/PLAN.md"
        p.rename(tmp_path / "other")
        p.symlink_to(tmp_path / "other")
    else:
        (tmp_path / "upload-v1/PLAN.md").write_text("changed")
    with pytest.raises((ValueError, OSError)):
        adapter.main()
    assert calls == []


def test_local_retry_has_zero_remote_rehash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, calls = stage(tmp_path, monkeypatch)
    original = adapter.publish_exclusive

    def fail_receipt(path: Path, raw: bytes) -> None:
        if path.name == "training-physical-closure-v1.json":
            raise OSError("receipt failure")
        original(path, raw)

    monkeypatch.setattr(adapter, "publish_exclusive", fail_receipt)
    with pytest.raises(OSError, match="receipt failure"):
        adapter.main()
    assert calls == ["remote"]
    assert (tmp_path / "training-collector-resource-contract-response-v1.json").exists()
    assert not (tmp_path / "retrieved-training-v1").exists()
    monkeypatch.setattr(adapter, "publish_exclusive", original)
    adapter.main()
    assert calls == ["remote"]


def test_frozen_real_builder_manifest_uses_remote_bindings() -> None:
    real = json.loads((HERE / "upload-manifest-v1.json").read_text())
    assert set(real["files"]) == adapter.EXPECTED_INSTALL_NAMES
    for name, binding in real["files"].items():
        assert binding["path"] == str(Path(real["remote_directory"]) / name)
        raw = adapter.read_regular(HERE / "upload-v1" / name)
        assert len(raw) == binding["bytes"]
        assert hashlib.sha256(raw).hexdigest() == binding["sha256"]


@pytest.mark.parametrize("target", ["wrapper", "failure"])
def test_same_size_atomic_replacement_preserves_raw_but_rejects_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    _, calls = stage(tmp_path, monkeypatch)
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_bytes(Path(adapter.__file__).read_bytes())
    monkeypatch.setattr(adapter, "__file__", str(wrapper))
    prior = adapter.operate.transport()._remote_python
    path = (
        wrapper
        if target == "wrapper"
        else tmp_path / "collector-local-preflight-failure-v1.json"
    )

    def replace(*args: Any, **kwargs: Any) -> Any:
        response = prior(*args, **kwargs)
        alternate = tmp_path / "replacement"
        alternate.write_bytes(path.read_bytes())
        alternate.replace(path)
        return response

    monkeypatch.setattr(
        adapter.operate, "transport", lambda: SimpleNamespace(_remote_python=replace)
    )
    with pytest.raises(ValueError, match="changed during collection"):
        adapter.main()
    assert calls == ["remote"]
    assert (tmp_path / "training-collector-resource-contract-response-v1.json").exists()
    assert not (tmp_path / "training-physical-closure-v1.json").exists()


def test_failure_tamper_rejected_before_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, calls = stage(tmp_path, monkeypatch)
    path = tmp_path / "collector-local-preflight-failure-v1.json"
    path.write_text(path.read_text().replace('"remote_calls": 0', '"remote_calls": 1'))
    with pytest.raises(ValueError, match="preserved local preflight failure"):
        adapter.main()
    assert calls == []


def validate_actual_optimizer(
    first: dict[str, Any], final: dict[str, Any], changed_manifest: Any = None
) -> None:
    source = adapter.REMOTE_CHECK
    block = source[
        source.index("for label,value,step in ((") : source.index("exact(summary,")
    ]
    manifest = json.loads(
        (HERE / "upload-v1/starting-adapter-manifest.json").read_text()
    )

    if changed_manifest is not None:
        manifest = changed_manifest

    def exact(value: Any, keys: set[str], _label: str) -> None:
        if set(value) != keys:
            raise RuntimeError("fields changed")

    def flags(value: Any, _label: str) -> None:
        if any(value.get(k) is not v for k, v in adapter.base.FLAGS.items()):
            raise RuntimeError("flags changed")

    exec(
        compile(block, "<actual-optimizer-validator>", "exec"),
        {
            "optimizer": first,
            "optimizer_final": final,
            "start_manifest": manifest,
            "FLAGS": adapter.base.FLAGS,
            "exact": exact,
            "flags": flags,
        },
    )


def actual_optimizer() -> tuple[dict[str, Any], dict[str, Any]]:
    data = json.loads((HERE / "optimizer-contract-diagnostic-v1.json").read_text())[
        "files"
    ]
    return data["optimizer-state-after-first-update.json"]["document"], data[
        "optimizer-state-final.json"
    ]["document"]


def test_actual_producer_parameter_inventory_excludes_four_fixed_buffers() -> None:
    first, final = actual_optimizer()
    assert first["parameters"] == 9
    validate_actual_optimizer(first, final)


@pytest.mark.parametrize(
    "mutation", ["missing", "extra_buffer", "duplicate", "shape", "step", "order"]
)
def test_actual_optimizer_contract_still_rejects_invalid_states(mutation: str) -> None:
    first, final = actual_optimizer()
    if mutation == "missing":
        first["rows"].pop()
        first["parameters"] -= 1
    elif mutation == "extra_buffer":
        first["rows"].append({"name": "x_mean", "shape": [40, 1, 4096], "step": 1.0})
        first["parameters"] += 1
    elif mutation == "duplicate":
        first["rows"][1] = dict(first["rows"][0])
    elif mutation == "shape":
        first["rows"][0]["shape"] = [40, 4096, 255]
    elif mutation == "step":
        first["rows"][0]["step"] = 2.0
    else:
        first["rows"].reverse()
    with pytest.raises(RuntimeError):
        validate_actual_optimizer(first, final)


@pytest.mark.parametrize(
    "mutation", ["extra", "missing_buffer", "buffer_shape", "parameter_shape"]
)
def test_actual_manifest_partition_is_exact(mutation: str) -> None:
    first, final = actual_optimizer()
    manifest = json.loads(
        (HERE / "upload-v1/starting-adapter-manifest.json").read_text()
    )
    if mutation == "extra":
        manifest["tensors"].append({"name": "unexpected", "shape": [1]})
    elif mutation == "missing_buffer":
        manifest["tensors"] = [r for r in manifest["tensors"] if r["name"] != "x_mean"]
    else:
        name = "x_mean" if mutation == "buffer_shape" else "encoder"
        next(r for r in manifest["tensors"] if r["name"] == name)["shape"] = [1]
    with pytest.raises(RuntimeError, match="parameter/buffer inventory"):
        validate_actual_optimizer(first, final, manifest)


def actual_resources() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    d = json.loads((HERE / "resource-contract-diagnostic-v1.json").read_text())["files"]
    return d["admission.json"]["document"], d["resources.jsonl"]["document"]


def resource_validators() -> dict[str, Any]:
    import math

    s = adapter.REMOTE_CHECK
    block = s[s.index("def admissionproof(") : s.index("def canonical(")]

    def exact(value: Any, keys: set[str], _label: str) -> None:
        if set(value) != keys:
            raise RuntimeError("fields changed")

    ns = {
        "CUDA": adapter.base.CUDA,
        "exact": exact,
        "finite": lambda x: type(x) in (int, float) and math.isfinite(x),
    }
    exec(compile(block, "<actual-capacity-validators>", "exec"), ns)
    return ns


def test_all_actual_962_rows_and_admission_pass_unchanged_caps() -> None:
    admission, rows = actual_resources()
    ns = resource_validators()
    ns["admissionproof"](admission, 172609310253)
    assert len(rows) == 962 and admission["gpu"]["free_bytes"] >= 50 << 30
    assert min(r["gpu"]["free_bytes"] for r in rows) < 50 << 30
    for row in rows:
        ns["resourceproof"](row, 529959, admission["gpu"]["total_bytes"])


@pytest.mark.parametrize(
    "mutation",
    [
        "admission_low",
        "negative_free",
        "excess_free",
        "own_cap",
        "allocator_cap",
        "host_floor",
        "rss_cap",
        "disk_floor",
        "gpu_total",
    ],
)
def test_resource_contract_preserves_actual_bounds(mutation: str) -> None:
    admission, rows = actual_resources()
    row = rows[0]
    ns = resource_validators()
    if mutation == "admission_low":
        admission["gpu"]["free_bytes"] = (50 << 30) - 1
        with pytest.raises(RuntimeError):
            ns["admissionproof"](admission, 172609310253)
        return
    if mutation == "negative_free":
        row["gpu"]["free_bytes"] = -1
    elif mutation == "excess_free":
        row["gpu"]["free_bytes"] = row["gpu"]["total_bytes"] + 1
    elif mutation == "own_cap":
        row["own_bytes"] = (43 << 30) + 1
        row["processes"][0]["used_bytes"] = row["own_bytes"]
    elif mutation == "allocator_cap":
        row["peak_reserved_bytes"] = (44 << 30) + 1
    elif mutation == "host_floor":
        row["host_memory"]["available_bytes"] = (64 << 30) - 1
    elif mutation == "rss_cap":
        row["host_memory"]["process_rss_bytes"] = (64 << 30) + 1
    elif mutation == "disk_floor":
        row["free_disk_bytes"] = (30 << 30) - 1
    else:
        row["gpu"]["total_bytes"] += 1
    with pytest.raises(RuntimeError):
        ns["resourceproof"](row, 529959, admission["gpu"]["total_bytes"])
