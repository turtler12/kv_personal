from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent.parent


def module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


subject = module(ROOT / "multi_source_probe.py", "multisource_probe_tests")
frozen = module(PARENT / "layer_metrics.py", "multisource_frozen_metrics_tests")


def test_exact_treatment_partition_deduplicates_anchor_zero() -> None:
    assert len(subject.TREATED) == 25
    assert subject.UNTREATED == (0, 1, 2, 7, 8, 27, 31)
    assert subject.DEPTH[0] == 0 and subject.PRIMARY[0] == 1
    assert set(subject.TREATED).isdisjoint(subject.UNTREATED)
    assert set(subject.TREATED) | set(subject.UNTREATED) == set(range(32))


def test_release_cuda_clears_workspace_between_sync_and_empty_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    state = {"allocated": 32 * 1024**2, "reserved": 144 * 1024**2}
    fake = SimpleNamespace(
        _C=SimpleNamespace(
            _cuda_clearCublasWorkspaces=lambda: (
                events.append("clear_cublas"), state.__setitem__("allocated", 0)
            )[-1]
        ),
        cuda=SimpleNamespace(
            synchronize=lambda: events.append("synchronize"),
            empty_cache=lambda: (
                events.append("empty_cache"), state.__setitem__("reserved", 0)
            )[-1],
        ),
    )
    monkeypatch.setattr(subject.gc, "collect", lambda: events.append("gc"))
    subject.release_cuda(fake)
    assert events == ["gc", "synchronize", "clear_cublas", "empty_cache", "synchronize"]
    assert state == {"allocated": 0, "reserved": 0}


def test_baseline_replays_frozen_kernel_ridge_exactly() -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(17)
    source_fit = torch.randn(36, 8, 2048, generator=generator)
    target_fit = torch.randn(32, 8, 6144, generator=generator)
    source_eval = torch.randn(36, 8, 2048, generator=generator)
    target_eval = torch.randn(32, 8, 6144, generator=generator)
    observed = subject.fit_evaluate(
        source_fit, target_fit, source_eval, target_eval, torch, per_document=4
    )["baseline"]
    expected = frozen.centered_kernel_ridge_predictability(
        source_fit, target_fit, source_eval, target_eval, torch,
        samples_per_document=4,
    )
    for target, source in enumerate(subject.PRIMARY):
        assert observed["lambdas"][target] == pytest.approx(
            float(expected["lambdas"][source]), abs=1e-12
        )
        for channel in ("k", "v"):
            assert observed[channel][target] == pytest.approx(
                float(expected[channel + "_r2"][source, target]), abs=1e-12
            )
            assert observed["document_" + channel][target] == pytest.approx(
                expected["document_" + channel + "_r2"][:, source, target].tolist(),
                abs=1e-12,
            )


def test_evidence_persists_replayable_error_totals() -> None:
    modes = {}
    for offset, mode in enumerate(("baseline", "treatment", "shuffled")):
        modes[mode] = {
            "lambdas": [float(layer + 1) for layer in range(32)],
            "document_k_error": [[float(layer + offset)] for layer in range(32)],
            "document_k_total": [[10.0] for _ in range(32)],
            "document_v_error": [[float(layer + offset + 1)] for layer in range(32)],
            "document_v_total": [[20.0] for _ in range(32)],
        }
    value = subject.evidence("selection", ["fit"], ["case"], modes)
    assert value["rows"][0]["layers"][3]["treatment"] == {
        "k_error": 4.0, "k_total": 10.0, "v_error": 5.0, "v_total": 20.0
    }
    assert all(value[key] is False for key in subject.FLAGS)


def test_combined_kv_geometry_is_mandatory() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="geometry"):
        subject.fit_evaluate(
            torch.zeros(36, 4, 1024), torch.zeros(32, 4, 6144),
            torch.zeros(36, 4, 1024), torch.zeros(32, 4, 6144), torch,
        )


def test_validate_protocol_rejects_partition_or_flag_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = []
    for split, count in (("fit", 32), ("selection", 32), ("validation", 64)):
        rows.extend({"case_id": f"{split}-{i}", "split": split,
                     "positions": list(range(8)), "probe_positions": list(range(8)),
                     "sample": {"path": "/bound", "bytes": 1, "sha256": "0" * 64}}
                    for i in range(count))
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps({"schema": "qwen-phi-multisource-samples/v1",
                                   "rows": rows, **subject.FLAGS}))
    acceptance = tmp_path / "acceptance.json"
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"primary": "primary_monotone", "mappings": {
        "primary_monotone": {"source_by_target": list(subject.PRIMARY)}}}))
    def bound(path: Path) -> dict[str, Any]:
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": subject.sha(path)}
    acceptance.write_text(json.dumps({
        "schema": "layer-audit-gh200-admission-retry-independent-acceptance/v1",
        "verdict": "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT",
        "bindings": {"result": {"sha256": subject.sha(other)},
                     "frozen_mappings": {"sha256": subject.sha(other)}},
        **subject.FLAGS,
    }))
    cleanup = tmp_path / "cleanup.json"
    cleanup.write_text(json.dumps({"allocated_bytes": 33_554_432,
                                   "reserved_bytes": 150_994_944,
                                   "strict_zero": False}))
    failed = tmp_path / "FAILED.json"
    failed.write_text(json.dumps({"error": "probe CUDA cleanup was not strict-zero"}))
    diagnostic = tmp_path / "workspace-cache-diagnostic-v1.json"
    diagnostic.write_text(json.dumps({
        "standard_barrier_without_workspace_clear": {
            "allocated_bytes": 33_554_432, "reserved_bytes": 33_554_432},
        "after_workspace_clear": {"allocated_bytes": 0, "reserved_bytes": 0},
        "models_loaded": False, "source_tensors_read": False,
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid": 25085,
    }))
    protocol = {"schema": subject.SCHEMA, "protocol_sha256": "p", "worker_id": "gh200",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109", "protected_pid": 25085,
        "minimum_free_bytes": 50 * 1024**3, "allocator_limit_bytes": 44 * 1024**3,
        "process_ceiling_bytes": 48 * 1024**3, "timeout_seconds": 1800,
        "ridge_fraction": .01, "bootstrap_samples": 10000, "bootstrap_seed": 2026100203,
        "treated_targets": list(subject.TREATED), "untreated_targets": list(subject.UNTREATED),
        "primary_map": list(subject.PRIMARY), "depth_map": list(subject.DEPTH),
        "support_gates": {"mean_k_delta": .02, "mean_v_delta": .02,
            "joint_layers": 16, "bootstrap_lower_strictly_positive": True,
            "null_k_delta": .02, "null_v_delta": .02, "untreated_tolerance": 1e-10},
        "lock": {"path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
                 "device": 64769, "inode": 19190451},
        "samples": bound(samples), "audit_acceptance": bound(acceptance),
        "audit_result": bound(other), "frozen_mappings": bound(other),
        "cleanup_failure": bound(cleanup), "failed_execution": bound(failed),
        "code": {name: bound(other) for name in {
            "multi_source_probe.py", "compare_probe.py", "queue_job.py", "PLAN.md",
            "sample-manifest-v1.json", "audit-acceptance-v1.json"}},
        **subject.FLAGS}
    protocol["code"]["workspace-cache-diagnostic-v1.json"] = bound(diagnostic)
    protocol["postprocessor"] = protocol["code"]["compare_probe.py"]
    assert len(subject.validate_protocol(protocol, "p")["rows"]) == 128
    protocol["treated_targets"] = list(subject.TREATED[:-1])
    with pytest.raises(ValueError, match="contract"):
        subject.validate_protocol(protocol, "p")


def test_cli_uses_operator_protocol_sha_name() -> None:
    text = (ROOT / "multi_source_probe.py").read_text()
    assert '"--protocol-sha256"' in text
    assert '"--sha256"' not in text


def test_validate_only_receipt_and_queue_owned_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    protocol_path = tmp_path / "protocol.json"
    parent = tmp_path / "attempt-v1" / "gh200"
    protocol_path.write_text(json.dumps({"output_root": str(parent), "timeout_seconds": 1}))
    monkeypatch.setattr(subject, "sha", lambda _path: "bound")
    monkeypatch.setattr(subject, "validate_protocol", lambda *_args: {"rows": []})
    monkeypatch.setattr(
        sys, "argv", ["probe", "--protocol", str(protocol_path),
                      "--protocol-sha256", "bound", "--validate-only"],
    )
    assert subject.main() == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["protocol_sha256"] == "bound"
    assert receipt["cpu_validation_passed"] is True
    assert receipt["gpu_started"] is False

    monkeypatch.setattr(
        subject, "execute", lambda *_args: {"schema": subject.RESULT_SCHEMA, **subject.FLAGS}
    )
    monkeypatch.setattr(
        sys, "argv", ["probe", "--protocol", str(protocol_path),
                      "--protocol-sha256", "bound"],
    )
    assert subject.main() == 0
    assert (parent / "run-v1" / "RUN.json").is_file()
    assert (parent / "run-v1" / "WORK-COMPLETE.json").is_file()
    assert not (parent / "RUN.json").exists()


def test_built_protocol_output_is_queue_parent_not_child_run() -> None:
    protocol = json.loads((ROOT / "protocol-gh200-v1.json").read_text())
    assert protocol["output_root"].endswith(
        "/qwen-phi-multisource-probe-v1-cleanup-retry-v1/attempt-v1/gh200"
    )
    assert not protocol["output_root"].endswith("/run-v1")


def test_publication_interruption_never_exposes_partial_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "receipt.json"
    original = subject.json.dump
    monkeypatch.setattr(
        subject.json, "dump",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        subject.write(output, {"complete": True})
    assert not output.exists() and list(tmp_path.iterdir()) == []
    monkeypatch.setattr(subject.json, "dump", original)
    subject.write(output, {"complete": True})
    with pytest.raises(FileExistsError):
        subject.write(output, {"complete": False})
    assert json.loads(output.read_text()) == {"complete": True}


def test_numerical_primary_survives_cleanup_failure_with_durable_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Lock:
        def fileno(self) -> int:
            return 1
        def close(self) -> None:
            return None

    cuda = SimpleNamespace(
        matmul=SimpleNamespace(allow_tf32=False),
        get_device_properties=lambda _index: SimpleNamespace(total_memory=100),
        set_per_process_memory_fraction=lambda _fraction: None,
        empty_cache=lambda: None,
        synchronize=lambda: None,
        memory_allocated=lambda: 1,
        memory_reserved=lambda: 1,
    )
    fake_torch = SimpleNamespace(
        set_num_threads=lambda _value: None,
        manual_seed=lambda _value: None,
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=False),
        ),
        cuda=cuda,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(subject, "acquire", lambda _protocol: Lock())
    monkeypatch.setattr(subject, "admission", lambda _protocol: {"ok": True})
    monkeypatch.setattr(subject.fcntl, "flock", lambda *_args: None)
    monkeypatch.setattr(
        subject, "_numerics",
        lambda *_args: (_ for _ in ()).throw(ValueError("numerical primary")),
    )
    protocol = {"allocator_limit_bytes": 44, "process_ceiling_bytes": 48}
    with pytest.raises(ValueError, match="numerical primary"):
        subject.execute(protocol, {"rows": []}, tmp_path)
    evidence = json.loads((tmp_path / "primary-error.json").read_text())
    assert evidence["error"] == "numerical primary"
    assert "_numerics" in evidence["traceback"]
