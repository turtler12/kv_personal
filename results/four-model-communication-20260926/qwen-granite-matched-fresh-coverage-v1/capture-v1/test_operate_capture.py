from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parent


def load_operator():
    path = ROOT / "operate_capture.py"
    spec = importlib.util.spec_from_file_location("cache_capture_operator_tested", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_is_exact_and_unqualified() -> None:
    operator = load_operator()
    files = {
        "capture_phase.py": {"sha256": "d" * 64},
        "launch_capture.py": {"sha256": "l" * 64},
        "collect_capture.py": {"sha256": "o" * 64},
        "data-independent-acceptance-v1.json": {"sha256": "i" * 64},
    }
    review = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-independent-readiness/v1",
        "verdict": "APPROVE_SOURCE_CAPTURE_RUN",
        "approved": True,
        "config_sha256": "c" * 64,
        "manifest_sha256": "m" * 64,
        "archive_sha256": "a" * 64,
        "driver_sha256": "d" * 64,
        "launcher_sha256": "l" * 64,
        "collector_sha256": "o" * 64,
        "data_acceptance_sha256": "i" * 64,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    operator.validate_review(review, "c" * 64, "m" * 64, "a" * 64, files)
    with pytest.raises(ValueError, match="readiness"):
        operator.validate_review(
            {**review, "extra": False}, "c" * 64, "m" * 64, "a" * 64, files
        )
    with pytest.raises(ValueError, match="readiness"):
        operator.validate_review(
            {**review, "route_qualified": True}, "c" * 64, "m" * 64, "a" * 64, files
        )


def test_transport_compiles_exact_verified_bytes_after_path_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operator = load_operator()
    original = ROOT.parent.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    raw = original.read_bytes()
    fake_root = tmp_path / "study/capture-v1"
    fake_root.mkdir(parents=True)
    source = tmp_path / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    source.parent.mkdir()
    source.write_bytes(raw)
    monkeypatch.setattr(operator, "ROOT", fake_root)
    original_read = Path.read_bytes

    def replacing_read(path: Path) -> bytes:
        value = original_read(path)
        if path == source:
            replacement = source.with_suffix(".new")
            replacement.write_bytes(
                b"raise RuntimeError('unverified replacement')\n".ljust(
                    len(value), b" "
                )
            )
            replacement.replace(source)
        return value

    monkeypatch.setattr(Path, "read_bytes", replacing_read)
    transport = operator.transport()
    assert transport.ROOT == fake_root
    assert callable(transport._local_bundle)


def test_cpu_preflight_requires_exact_receipt_and_versions() -> None:
    operator = load_operator()
    helpers = sorted(
        (
            "roster_runtime",
            "resource_guard",
            "mesh_architectures",
            "mesh_rendering",
            "continuation_scoring",
            "transfer_runtime",
            "fit_probe",
            "mesh_adapter",
            "selected_layer_training",
            "transfer_controls",
        )
    )
    receipt = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-cpu-validation/v1",
        "config_sha256": "c" * 64,
        "cpu_validation_passed": True,
        "cases_verified": 1024,
        "reused_source_files_verified": 0,
        "imported_helpers": helpers,
        "torch_imported": True,
        "cuda_initialized": False,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    base = SimpleNamespace(
        REMOTE_PYTHON="python",
        _remote_command=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(receipt)
        ),
        _remote_python=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(versions)
        ),
    )
    assert (
        operator.cpu_preflight(base, operator.REMOTE / "code-v1/config.json", "c" * 64)[
            "runtime_versions"
        ]
        == versions
    )
    bad = dict(receipt, cases_verified=63)
    base._remote_command = lambda *_args, **_kwargs: SimpleNamespace(
        stdout=json.dumps(bad)
    )
    with pytest.raises(ValueError, match="CPU preflight"):
        operator.cpu_preflight(base, operator.REMOTE / "code-v1/config.json", "c" * 64)
