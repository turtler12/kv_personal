from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent


def load() -> Any:
    name = "phi_granite_initializer_diagnostic"
    spec = importlib.util.spec_from_file_location(
        name, HERE / "diagnose_initializer.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def diagnostic() -> Any:
    return load()


def tiny_manifest(_torch: Any, module: Any) -> dict[str, Any]:
    digest = hashlib.sha256()
    finite = True
    parameters = 0
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        finite = finite and (
            not value.is_floating_point() or bool(torch.isfinite(value).all())
        )
        parameters += int(value.numel())
    return {
        "manifest_sha256": digest.hexdigest(),
        "finite": finite,
        "parameters": parameters,
    }


class TinyAdapter(torch.nn.Module):
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        super().__init__()
        self.register_buffer("selected", torch.tensor([0]))
        self.register_buffer("x_mean", torch.zeros(1, 1, 4))
        self.register_buffer("x_scale", torch.ones(1, 1, 4))
        self.register_buffer("y_mean", torch.zeros(1, 1, 1))
        self.register_buffer("y_scale", torch.ones(1, 1, 1))
        self.encoder = torch.nn.Parameter(torch.ones(1, 4, 1))
        self.decoder = torch.nn.Parameter(torch.ones(1, 1, 1))

    def initialize(
        self, captures: Any, *, ridge: float, maximum_tokens: int
    ) -> list[dict[str, Any]]:
        assert ridge == 0.01 and maximum_tokens == 16384 and len(captures) == 1
        return [{"layer": 0, "rows": 2, "normalized_mse": math.inf}]


def test_sanitize_preserves_json_and_labels_nonfinite(diagnostic: Any) -> None:
    value = diagnostic.sanitize(
        {"nan": math.nan, "positive": math.inf, "negative": -math.inf, "finite": 3.5}
    )
    assert value == {
        "nan": "NaN",
        "positive": "Infinity",
        "negative": "-Infinity",
        "finite": 3.5,
    }
    json.dumps(value, allow_nan=False)


def test_report_field_evidence_pinpoints_nonfinite_mse(diagnostic: Any) -> None:
    row = diagnostic._field_evidence(
        {"layer": 0, "rows": 32, "normalized_mse": math.inf}, 0
    )
    assert row["layer"]["valid"] is True
    assert row["rows"]["valid"] is True
    assert row["normalized_mse"] == {
        "type": "float",
        "value": "Infinity",
        "finite": False,
    }
    assert row["valid"] is False


def test_probe_records_raw_failure_and_reconstructs_float32_overflow(
    diagnostic: Any,
) -> None:
    sink: dict[str, Any] = {}
    roster = SimpleNamespace(parameter_manifest=tiny_manifest)
    probe = diagnostic.probing_adapter(TinyAdapter, torch, roster, sink)
    adapter = probe()
    huge = torch.full((1, 2, 2), 1.0e20, dtype=torch.float32)
    target = torch.zeros((1, 2, 1), dtype=torch.float32)
    reports = adapter.initialize(
        [{"source": huge, "target": target}], ridge=0.01, maximum_tokens=16384
    )
    assert reports[0]["normalized_mse"] == math.inf
    assert sink["report_fields"][0]["valid"] is False
    layer = sink["reconstruction"][0]
    assert layer["mse_float32"] == "Infinity"
    assert layer["mse_float32_finite"] is False
    assert layer["mse_float64_finite"] is True
    assert layer["prediction_float32"]["finite"] is True
    assert layer["residual_float32"]["finite"] is True
    assert layer["coefficient_unchanged_by_diagnostic"] is True
    assert sink["reconstruction_parameter_unchanged"] is True


def test_probe_returns_original_reports_unchanged_to_helper(diagnostic: Any) -> None:
    sink: dict[str, Any] = {}
    probe = diagnostic.probing_adapter(
        TinyAdapter, torch, SimpleNamespace(parameter_manifest=tiny_manifest), sink
    )
    reports = probe().initialize(
        [{"source": torch.ones((1, 2, 2)), "target": torch.zeros((1, 2, 1))}],
        ridge=0.01,
        maximum_tokens=16384,
    )
    assert reports is sink["raw_reports"]
    assert reports == [{"layer": 0, "rows": 2, "normalized_mse": math.inf}]


def test_validate_protocol_rejects_mutated_capture_binding(
    diagnostic: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = HERE / "diagnose_initializer.py"
    v1 = tmp_path / "protocol-v1.json"
    failed = tmp_path / "failed" / "run-v1"
    source = failed / "source"
    source.mkdir(parents=True)
    captures = source / "captures.json"
    captures.write_text("{}")
    v1.write_text(
        json.dumps({"output_root": str(failed.parent), "data": {"sha256": "d" * 64}})
    )
    evidence = {}
    for key, relative in {
        "v1_run_record": "RUN.json",
        "source_parameter_before": "source/parameter-before.json",
        "source_parameter_after": "source/parameter-after.json",
        "source_cleanup": "source/cleanup.json",
    }.items():
        path = failed / relative
        path.write_text("{}")
        evidence[key] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": diagnostic.sha(path),
        }
    protocol = {
        "schema": diagnostic.SCHEMA,
        "seed": 2026100103,
        "timeout_seconds": 600,
        "training_authorized": False,
        "dev_access_allowed": False,
        "quality_certified": False,
        "promotion_allowed": False,
        "source_manifest_sha256": diagnostic.SOURCE_MANIFEST_SHA256,
        "cuda": {
            "gpu_uuid": diagnostic.GPU_UUID,
            "protected_pid": diagnostic.PROTECTED_PID,
        },
        "code": {
            "diagnose_initializer": {
                "path": str(script),
                "bytes": script.stat().st_size,
                "sha256": diagnostic.sha(script),
            }
        },
        "v1_protocol": {
            "path": str(v1),
            "bytes": v1.stat().st_size,
            "sha256": diagnostic.V1_PROTOCOL_SHA256,
        },
        "source_captures_index": {
            "path": str(captures),
            "bytes": captures.stat().st_size,
            "sha256": "0" * 64,
        },
        "failed_run_root": str(failed),
        "output_root": str(tmp_path / "output"),
        **evidence,
    }
    path = tmp_path / "diagnostic.json"
    path.write_text(json.dumps(protocol))
    original_sha = diagnostic.sha
    monkeypatch.setattr(
        diagnostic,
        "sha",
        lambda candidate: (
            "p" * 64
            if candidate == path
            else diagnostic.V1_PROTOCOL_SHA256
            if candidate == v1
            else original_sha(candidate)
        ),
    )
    with pytest.raises(ValueError, match="bound file changed"):
        diagnostic.validate_protocol(path, "p" * 64)


def test_real_retrieved_source_evidence_accepts_unordered_capture_index(
    diagnostic: Any,
) -> None:
    study = HERE.parent
    run = study / "retrieved-v1/h100/run-v1"
    payload = json.loads((study / "cases-v1.json").read_text())
    captures = run / "source/captures.json"

    def bound(path: Path) -> dict[str, Any]:
        return {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": diagnostic.sha(path),
        }

    protocol = {
        "failed_run_root": str(run),
        "v1_run_record": bound(run / "RUN.json"),
        "source_parameter_before": bound(run / "source/parameter-before.json"),
        "source_parameter_after": bound(run / "source/parameter-after.json"),
        "source_cleanup": bound(run / "source/cleanup.json"),
    }
    result = diagnostic.verify_source_evidence(
        protocol,
        {"data": {"sha256": "data"}},
        payload,
        captures,
        SimpleNamespace(check=lambda record: Path(record["path"])),
    )
    assert result["capture_count"] == 160
    assert result["selected_ids"] == payload["initialization_ids"]
    assert result["source_cleanup_strict_zero"] is True


def complete_evidence(
    diagnostic: Any,
) -> tuple[dict[str, Any], list[Any], list[Any], list[str]]:
    ids = [f"train-{index}" for index in range(16)]
    declarations = [{"case_id": case_id} for case_id in ids]
    progress = [
        {
            "progress": {
                "stage": "initialization_teacher",
                "completed": index,
                "total": 16,
            },
            "resources": {"own_bytes": 1},
        }
        for index in range(1, 17)
    ]
    reports = [
        {
            "layer": layer,
            "rows": 100,
            "normalized_mse": math.inf if layer == 3 else float(layer),
        }
        for layer in range(40)
    ]
    tensor = {
        "shape": [1],
        "dtype": "torch.float32",
        "finite": True,
        "maximum_absolute_value": 1.0,
    }
    reconstruction = []
    for layer in range(40):
        row = {
            "layer": layer,
            "source_layer": round(layer * 31 / 39),
            "rows": 100,
            "mse_float32": "Infinity" if layer == 3 else 1.0,
            "mse_float32_finite": layer != 3,
            "mse_float64": 1.0,
            "mse_float64_finite": True,
            "coefficient_sha256_before_diagnostic": f"{layer:064x}",
            "coefficient_sha256_after_diagnostic": f"{layer:064x}",
            "coefficient_unchanged_by_diagnostic": True,
            "decoder_layer_sha256_after_copy": f"{layer:064x}",
        }
        for name in (
            "raw_x",
            "raw_y",
            "normalized_x",
            "normalized_y",
            "latent",
            "coefficient",
            "prediction_float32",
            "residual_float32",
            "prediction_float64",
            "residual_float64",
        ):
            row[name] = dict(tensor)
        reconstruction.append(row)
    manifest = {"finite": True, "manifest_sha256": "m" * 64}
    sink = {
        "raw_reports": reports,
        "report_fields": [
            diagnostic._field_evidence(row, index) for index, row in enumerate(reports)
        ],
        "reconstruction": reconstruction,
        "parameter_manifest_before_reconstruction": manifest,
        "parameter_manifest_after_reconstruction": manifest,
        "final_adapter_manifest": manifest,
        "reconstruction_parameter_unchanged": True,
        "all_parameters_finite": True,
    }
    return sink, progress, declarations, ids


def test_terminal_evidence_validator_requires_exact_complete_failure(
    diagnostic: Any,
) -> None:
    sink, progress, declarations, ids = complete_evidence(diagnostic)
    checks = diagnostic.validate_diagnostic_evidence(
        helper_succeeded=False,
        helper_error={
            "type": "FreshAdapterInitError",
            "message": "ridge initialization report changed",
        },
        sink=sink,
        progress=progress,
        declarations=declarations,
        initialization_ids=ids,
        expected_rows=100,
    )
    assert checks["diagnostic_evidence_complete"] is True


@pytest.mark.parametrize("mutation", ["early_failure", "missing_layer"])
def test_terminal_evidence_validator_rejects_incomplete_diagnostics(
    diagnostic: Any,
    mutation: str,
) -> None:
    sink, progress, declarations, ids = complete_evidence(diagnostic)
    error = {
        "type": "FreshAdapterInitError",
        "message": "ridge initialization report changed",
    }
    if mutation == "early_failure":
        error = {"type": "RuntimeError", "message": "early failure"}
    else:
        sink["reconstruction"] = sink["reconstruction"][:-1]
    with pytest.raises(ValueError):
        diagnostic.validate_diagnostic_evidence(
            helper_succeeded=False,
            helper_error=error,
            sink=sink,
            progress=progress,
            declarations=declarations,
            initialization_ids=ids,
            expected_rows=100,
        )


def test_real_failed_attempt_is_bound_and_pretraining(diagnostic: Any) -> None:
    run = HERE.parent / "retrieved-v1/h100/run-v1"

    def bound(path: Path) -> dict[str, Any]:
        return {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": diagnostic.sha(path),
        }

    result = diagnostic.verify_failed_attempt(
        {
            "failed_run_root": str(run),
            "v1_failed_record": bound(run / "FAILED.json"),
            "initialization_stage_error": bound(
                run / "initialization_scratch/stage-error.json"
            ),
        }
    )
    assert result["expected_error_type"] == "FreshAdapterInitError"
    assert result["training_started"] is False
    assert result["dev_accessed"] is False
