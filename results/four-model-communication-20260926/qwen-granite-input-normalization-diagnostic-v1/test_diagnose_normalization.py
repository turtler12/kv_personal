from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "diagnose_normalization_under_test", ROOT / "diagnose_normalization.py"
)
assert SPEC and SPEC.loader
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


class _Adapter:
    training = False

    def to(self, *_args: Any, **_kwargs: Any) -> _Adapter:
        return self

    def parameters(self) -> list[Any]:
        return []


def _frozen_model() -> Any:
    return SimpleNamespace(training=False, parameters=lambda: [])


def _case(index: int, bucket: str) -> dict[str, Any]:
    return {
        "id": f"case-{index:02d}",
        "article_sha256": f"{index + 1000:064x}",
        "prefix_bucket": bucket,
    }


def test_selection_is_balanced_disjoint_and_stat_bound(tmp_path: Path) -> None:
    calibration = [
        _case(i, "approximately-256" if i < 16 else "approximately-512")
        for i in range(32)
    ]
    measurement = [
        _case(i, "approximately-256" if i < 48 else "approximately-512")
        for i in range(32, 64)
    ]
    records = []
    for case in calibration + measurement:
        path = tmp_path / f"{case['id']}.pt"
        path.write_bytes(b"capture")
        records.append(
            {
                "case_id": case["id"],
                "study_split": "training",
                "provenance": "matched_fresh_new_source_capture",
                "file": driver.binding(b"capture", path),
                "stat_identity": driver.stat_identity(path),
            }
        )
    selection = {
        "schema": driver.SELECTION_SCHEMA,
        "provenance": {
            "data": {"path": "/data.json", "bytes": 1, "sha256": "a" * 64},
            "source_manifest": {
                "path": "/source.json",
                "bytes": 1,
                "sha256": "b" * 64,
            },
        },
        "selection_rule": "first-16-per-bucket-then-next-16-per-bucket",
        "calibration": {
            "case_ids": [row["id"] for row in calibration],
            "case_ids_sha256": hashlib.sha256(
                (
                    json.dumps(
                        [row["id"] for row in calibration], sort_keys=True, indent=2
                    )
                    + "\n"
                ).encode()
            ).hexdigest(),
            "original_steps": list(range(1, 33)),
            "cases": calibration,
            "records": records[:32],
            "bucket_counts": {"approximately-256": 16, "approximately-512": 16},
        },
        "measurement": {
            "case_ids": [row["id"] for row in measurement],
            "case_ids_sha256": hashlib.sha256(
                (
                    json.dumps(
                        [row["id"] for row in measurement], sort_keys=True, indent=2
                    )
                    + "\n"
                ).encode()
            ).hexdigest(),
            "original_steps": list(range(33, 65)),
            "cases": measurement,
            "records": records[32:],
            "bucket_counts": {"approximately-256": 16, "approximately-512": 16},
        },
        "case_disjoint": True,
        "article_disjoint": True,
        "source_file_disjoint": True,
        "outcome_blind": True,
        "tensor_values_read": False,
        "new_dev_cases": 0,
        **driver.FLAGS,
    }
    observed = driver._validate_selection(selection)
    assert list(observed["source_by_id"]) == [
        row["id"] for row in calibration + measurement
    ]
    selection["measurement"]["cases"][0]["article_sha256"] = calibration[0][
        "article_sha256"
    ]
    with pytest.raises(driver.NormalizationDiagnosticError, match="articles overlap"):
        driver._validate_selection(selection)


def test_resource_projection_uses_reviewed_exact_fields_and_vocab_bound() -> None:
    projection = json.loads((ROOT / "resource-projection-v2.json").read_bytes())
    driver._validate_projection(projection)
    driver._validate_target_vocab(
        SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(vocab_size=49159))
        ),
        projection,
    )
    changed = json.loads(json.dumps(projection))
    changed["shapes"]["calibration_sampled_rows"] += 1
    with pytest.raises(driver.NormalizationDiagnosticError, match="projection changed"):
        driver._validate_projection(changed)
    with pytest.raises(
        driver.NormalizationDiagnosticError, match="vocabulary exceeds projection"
    ):
        driver._validate_target_vocab(
            SimpleNamespace(
                model=SimpleNamespace(config=SimpleNamespace(vocab_size=262145))
            ),
            projection,
        )


def test_cpu_resource_row_rejects_initialized_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(
        driver.NormalizationDiagnosticError, match="CUDA initialized during CPU"
    ):
        driver.cpu_resource_row("calibration-start", torch)


def test_append_json_rejects_zero_length_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Stream:
        def __enter__(self) -> Stream:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def write(self, _raw: Any) -> int:
            return 0

        def flush(self) -> None:
            raise AssertionError("flush must not follow a short write")

        def fileno(self) -> int:
            return -1

    monkeypatch.setattr(Path, "open", lambda *_args, **_kwargs: Stream())
    with pytest.raises(driver.NormalizationDiagnosticError, match="short metadata"):
        driver.append_json(tmp_path / "rows.jsonl", {"row": 1})


def test_cleanup_preserves_primary_without_python311_add_note() -> None:
    class Python310Error(RuntimeError):
        pass

    primary = Python310Error("primary")
    setattr(primary, "add_note", None)

    def fail_cleanup() -> None:
        raise RuntimeError("secondary")

    failures = driver._run_cleanup_steps(primary, [("cleanup", fail_cleanup)])
    assert failures == ["cleanup: RuntimeError: secondary"]
    assert getattr(primary, "cleanup_notes") == ["cleanup: RuntimeError: secondary"]


class _RuntimeAPI:
    def continuation_logits(
        self,
        runtime: Any,
        _rendered: Any,
        cache: Any = None,
        purpose: str | None = None,
    ) -> Any:
        if purpose is None:
            purpose = cache
        runtime.trace = [
            {
                "purpose": purpose,
                "cache_present": purpose != "frozen_native_full",
                "cache_seq_length": 2 if purpose != "frozen_native_full" else 0,
                "prefix_tokens_forwarded": 0 if purpose != "frozen_native_full" else 2,
                "used_native_prefix": purpose == "frozen_native_full",
                "generated_native_prefix": purpose == "frozen_native_full",
            }
        ]
        return torch.zeros((1, 64, 3))

    def prefix_cache(self, runtime: Any, _rendered: Any, purpose: str) -> str:
        runtime.trace = [{"purpose": purpose}]
        return "native-cache"


class _Scoring:
    def validate_execution(self, *_args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"purpose": kwargs["purpose"], "valid": True}

    def validate_prefill(self, *_args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"purpose": kwargs["purpose"], "valid": True}

    def score_logits(self, *_args: Any) -> dict[str, float]:
        return {"kl_native_to_arm": 0.0, "nll_delta": 0.0}


def test_measurement_freezes_native_before_three_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runtime = SimpleNamespace(trace=[], model=_frozen_model())
    order: list[str] = []
    runtime_api = _RuntimeAPI()
    original_logits = runtime_api.continuation_logits

    def logits(*args: Any, **kwargs: Any) -> Any:
        purpose = kwargs.get("purpose")
        if purpose is None and len(args) >= 4:
            purpose = args[3]
        order.append(str(purpose))
        return original_logits(*args, **kwargs)

    runtime_api.continuation_logits = logits  # type: ignore[method-assign]

    def arm_case(**kwargs: Any) -> dict[str, Any]:
        order.append(kwargs["arm"])
        return {
            "arm": kwargs["arm"],
            "metric_rows": [],
            "mapped": {},
            "physical_source_zero": {},
        }

    monkeypatch.setattr(driver, "_arm_case", arm_case)
    modules = {
        "fit_probe": SimpleNamespace(
            _render=lambda *_: {
                "prefix_ids": [1, 2],
                "continuation_ids": list(range(65)),
                "target_ids": list(range(64)),
                "geometry": {},
            }
        ),
        "mesh_rendering": SimpleNamespace(
            alignment_plan=lambda *_args, **_kwargs: "plan"
        ),
        "mesh_architectures": SimpleNamespace(
            cache_to_content=lambda *_: torch.zeros((40, 2, 4))
        ),
        "continuation_scoring": _Scoring(),
        "transfer_runtime": runtime_api,
    }
    row = driver.measure_case(
        case={
            "id": "case",
            "article_sha256": "a" * 64,
            "prefix_bucket": "approximately-256",
        },
        source_record={
            "source": SimpleNamespace(to=lambda _device: torch.ones((36, 2, 4))),
            "source_geometry": {},
        },
        arms={name: _Adapter() for name in driver.ARMS},
        runtime=runtime,
        modules=modules,
        torch=torch,
    )
    assert order[:2] == ["frozen_native_full", "frozen_native_cached"]
    assert order[2:] == list(driver.ARMS)
    assert row["native"]["parity"]["passed"] is True
    assert [item["arm"] for item in row["arms"]] == list(driver.ARMS)


def test_arm_case_executes_only_mapped_and_physical_zero_cached_suffixes() -> None:
    runtime = SimpleNamespace(trace=[], model=_frozen_model())
    calls: list[str] = []

    class Runtime(_RuntimeAPI):
        def continuation_logits(
            self,
            runtime: Any,
            rendered: Any,
            cache: Any = None,
            purpose: str | None = None,
        ) -> Any:
            calls.append(str(purpose))
            return super().continuation_logits(runtime, rendered, cache, purpose)

    modules = {
        "mesh_adapter": SimpleNamespace(
            map_content=lambda _adapter, source, _plan: source.clone()
        ),
        "mesh_architectures": SimpleNamespace(
            content_to_cache=lambda content, _model: content
        ),
        "continuation_scoring": _Scoring(),
        "transfer_runtime": Runtime(),
        "transfer_controls": SimpleNamespace(
            physical_zero=lambda source, _torch: (
                torch.zeros_like(source),
                {"exact_zero": True},
            )
        ),
        "cache_error_metrics": SimpleNamespace(
            compute_case_metrics=lambda _mapped, _native: [
                {
                    "layer": 0,
                    "component": "key",
                    "sse": 0.0,
                    "sst": 1.0,
                    "normalized_error": 0.0,
                }
            ]
        ),
    }
    result = driver._arm_case(
        arm=driver.ARMS[1],
        adapter=_Adapter(),
        source=torch.ones((40, 2, 4)),
        plan=object(),
        native=torch.ones((40, 2, 4)),
        native_logits=torch.zeros((1, 64, 3)),
        runtime=runtime,
        rendered={
            "prefix_ids": [1, 2],
            "continuation_ids": list(range(65)),
            "target_ids": list(range(64)),
        },
        modules=modules,
        torch=torch,
    )
    assert calls == [f"{driver.ARMS[1]}_mapped", f"{driver.ARMS[1]}_physical_zero"]
    assert result["physical_source_zero"]["control_proof"] == {"exact_zero": True}
    assert result["wrong_source_rerun"] is False
    assert result["seeded_control_rerun"] is False


def test_training_source_load_uses_stat_identity_and_rejects_replacement(
    tmp_path: Path,
) -> None:
    path = tmp_path / "source.pt"
    payload = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture/v1",
        "case_id": "case",
        "article_sha256": "a" * 64,
        "source_geometry": {"schema": "geometry"},
        "prefix_ids": [1, 2],
        "source": torch.ones((36, 2, 4), dtype=torch.float32),
    }
    torch.save(payload, path)
    record = {
        "case_id": "case",
        "article_sha256": "a" * 64,
        "source_geometry": {"schema": "geometry"},
        "prefix_ids_sha256": driver.canonical([1, 2]),
        "shape": [36, 2, 4],
        "dtype": "torch.float32",
        "file": {"path": str(path), "bytes": path.stat().st_size, "sha256": "x" * 64},
        "stat_identity": driver.stat_identity(path),
    }
    observed = driver._load_training_source(record, torch)
    assert tuple(observed["source"].shape) == (36, 2, 4)
    replacement = tmp_path / "replacement.pt"
    torch.save(payload, replacement)
    replacement.replace(path)
    with pytest.raises(driver.NormalizationDiagnosticError, match="identity changed"):
        driver._load_training_source(record, torch)


def test_arm_failure_releases_active_adapter_and_preserves_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    moved: list[tuple[str, str]] = []

    class TrackingAdapter(_Adapter):
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, device: Any, *_args: Any, **_kwargs: Any) -> TrackingAdapter:
            moved.append((self.name, str(device)))
            return self

    adapters = {name: TrackingAdapter(name) for name in driver.ARMS}
    calls = 0

    def arm_case(**_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("primary-arm-failure")
        return {"arm": driver.ARMS[0]}

    monkeypatch.setattr(driver, "_arm_case", arm_case)
    modules = {
        "fit_probe": SimpleNamespace(
            _render=lambda *_: {
                "prefix_ids": [1, 2],
                "continuation_ids": list(range(65)),
                "target_ids": list(range(64)),
                "geometry": {},
            }
        ),
        "mesh_rendering": SimpleNamespace(
            alignment_plan=lambda *_args, **_kwargs: "plan"
        ),
        "mesh_architectures": SimpleNamespace(
            cache_to_content=lambda *_: torch.zeros((40, 2, 4))
        ),
        "continuation_scoring": _Scoring(),
        "transfer_runtime": _RuntimeAPI(),
    }
    with pytest.raises(RuntimeError, match="primary-arm-failure"):
        driver.measure_case(
            case={
                "id": "case",
                "article_sha256": "a" * 64,
                "prefix_bucket": "approximately-256",
            },
            source_record={
                "source": SimpleNamespace(to=lambda _device: torch.ones((36, 2, 4))),
                "source_geometry": {},
            },
            arms=adapters,
            runtime=SimpleNamespace(trace=[], model=_frozen_model()),
            modules=modules,
            torch=torch,
        )
    assert moved == [
        (driver.ARMS[0], "cuda:0"),
        (driver.ARMS[0], "cpu"),
        (driver.ARMS[1], "cuda:0"),
        (driver.ARMS[1], "cpu"),
    ]


def test_adapter_cleanup_failure_does_not_replace_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class CleanupFailureAdapter(_Adapter):
        def to(self, device: Any, *_args: Any, **_kwargs: Any) -> CleanupFailureAdapter:
            if str(device) == "cpu":
                raise RuntimeError("cleanup-failure")
            return self

    def fail_arm(**_kwargs: Any) -> dict[str, Any]:
        raise ValueError("primary-arm-failure")

    monkeypatch.setattr(driver, "_arm_case", fail_arm)
    modules = {
        "fit_probe": SimpleNamespace(
            _render=lambda *_: {
                "prefix_ids": [1, 2],
                "continuation_ids": list(range(65)),
                "target_ids": list(range(64)),
                "geometry": {},
            }
        ),
        "mesh_rendering": SimpleNamespace(
            alignment_plan=lambda *_args, **_kwargs: "plan"
        ),
        "mesh_architectures": SimpleNamespace(
            cache_to_content=lambda *_: torch.zeros((40, 2, 4))
        ),
        "continuation_scoring": _Scoring(),
        "transfer_runtime": _RuntimeAPI(),
    }
    with pytest.raises(ValueError, match="primary-arm-failure") as caught:
        driver.measure_case(
            case={
                "id": "case",
                "article_sha256": "a" * 64,
                "prefix_bucket": "approximately-256",
            },
            source_record={
                "source": SimpleNamespace(to=lambda _device: torch.ones((36, 2, 4))),
                "source_geometry": {},
            },
            arms={name: CleanupFailureAdapter() for name in driver.ARMS},
            runtime=SimpleNamespace(trace=[], model=_frozen_model()),
            modules=modules,
            torch=torch,
        )
    assert any("cleanup-failure" in note for note in caught.value.__notes__)


def test_summary_reports_fixed_conditional_contrasts_only() -> None:
    rows = []
    for index in range(32):
        rows.append(
            {
                "bucket": "approximately-256" if index < 16 else "approximately-512",
                "arms": [
                    {
                        "arm": arm,
                        "metric_rows": [{"layer": 0}],
                        "mapped": {
                            "metrics": {
                                "kl_native_to_arm": float(i),
                                "nll_delta": float(i),
                            }
                        },
                        "physical_source_zero": {"metrics": {"kl_native_to_arm": 10.0}},
                    }
                    for i, arm in enumerate(driver.ARMS)
                ],
            }
        )
    summary = driver._summarize(rows)
    assert summary["conditional_contrasts"] == ["B-A", "C-B", "C-A"]
    assert summary["no_quality_or_optimal_map_claim"] is True
    assert (
        summary["buckets"]["approximately-256"][driver.ARMS[2]]["mapped_kl_mean"] == 2.0
    )


def test_cpu_main_emits_receipt_without_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "config.json"
    config.write_text("{}")
    expected = {"schema": driver.CPU_SCHEMA, "cuda_initialized": False}
    monkeypatch.setattr(driver, "cpu_validate", lambda *_args: expected)
    assert (
        driver.main(
            [
                "--config",
                str(config),
                "--config-sha256",
                "x",
                "--output",
                str(tmp_path / "out"),
                "--validate-only",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == expected
