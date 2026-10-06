from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def load_subject() -> Any:
    spec = importlib.util.spec_from_file_location("selected_layer_eval_phase_test", HERE / "eval_phase.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


subject = load_subject()


def test_frozen_science_contract() -> None:
    assert subject.LABELS == ("normalized_depth", "primary_monotone")
    assert subject.DIMENSIONS == {
        "source_layers": 32,
        "source_width": 8192,
        "target_layers": 40,
        "target_width": 2048,
        "rank": 256,
        "residual_rank": 64,
    }
    assert subject.TIMEOUT == 1800
    assert subject.INNER_TIMEOUT == 1680
    assert "fresh_dev_cases" in subject.TOP_KEYS
    assert "primary_mapping" in subject.TOP_KEYS
    assert "data" not in subject.TOP_KEYS
    assert "wrong_source_plan" not in subject.TOP_KEYS


def test_actual_fresh_dev_is_balanced_and_has_fixed_donor() -> None:
    data = json.loads((STUDY / "fresh-dev-candidate-repair-v1.json").read_text())
    acceptance = json.loads((STUDY / "fresh-dev-independent-acceptance-v1.json").read_text())
    assert data["schema"] == "olmo-granite-selected-layer-fresh-dev-preparation/v1"
    assert acceptance["verdict"] == "ACCEPT_FROZEN_FRESH_DEV_COHORT"
    assert acceptance["ordered_case_ids_sha256"] == data["case_ids_sha256"]
    assert len(data["cases"]) == 64
    for bucket in ("approximately-256", "approximately-512"):
        ids = [row["id"] for row in data["cases"] if row["prefix_bucket"] == bucket]
        assert len(ids) == 32
        assert {case_id: ids[(i + 1) % 32] for i, case_id in enumerate(ids)} == {
            case_id: data["wrong_source_ids"][case_id] for case_id in ids
        }


def test_acceptance_is_checked_before_fresh_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    touched: list[str] = []

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise subject.EvaluationPhaseError("training not accepted")

    def read(_config: Any, name: str) -> Any:
        touched.append(name)
        return {}

    monkeypatch.setattr(subject, "validate_acceptance", fail)
    monkeypatch.setattr(subject, "read_bound", read)
    with pytest.raises(subject.EvaluationPhaseError, match="training not accepted"):
        subject.validate_prerequisites({})
    assert touched == []


def test_checkpoint_metadata_distinguishes_depth_and_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flags = subject.FLAGS
    checkpoint = {"path": "/remote/endpoint.pt", "bytes": 10, "sha256": "a" * 64}
    mapping = list(range(40))
    depth = {
        "schema": "olmo-granite-route-training-checkpoint/v1",
        "label": "endpoint-02048",
        "step": 2048,
        "dimensions": subject.DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": subject.SEED,
        "objective": "pure_kl",
        "checkpoint": checkpoint,
        "adapter_manifest": {},
        **flags,
    }
    seeded = {
        "schema": "olmo-granite-selected-layer-initialization-checkpoint/v1",
        "label": "seeded-untrained",
        "step": 0,
        "dimensions": subject.DIMENSIONS,
        "mapping": "primary_monotone",
        "mapping_values": mapping,
        "seed": subject.SEED,
        "checkpoint": checkpoint,
        "adapter_manifest": {},
        **flags,
    }
    values = {"depth": depth, "seeded": seeded}
    monkeypatch.setattr(subject, "read_bound", lambda _config, key: values[key])
    config = {"depth_checkpoint": checkpoint, "seeded_checkpoint": checkpoint, "primary_mapping": mapping}
    assert subject.validate_checkpoint_metadata(
        config, "depth_checkpoint", "depth", depth["schema"], depth["label"], 2048, "normalized_depth"
    ) == depth
    assert subject.validate_checkpoint_metadata(
        config, "seeded_checkpoint", "seeded", seeded["schema"], seeded["label"], 0, "primary_monotone"
    ) == seeded
    values["seeded"] = dict(seeded, mapping_values=mapping[::-1])
    with pytest.raises(subject.EvaluationPhaseError, match="lineage"):
        subject.validate_checkpoint_metadata(
            config, "seeded_checkpoint", "seeded", seeded["schema"], seeded["label"], 0, "primary_monotone"
        )


def test_load_adapter_uses_candidate_specific_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    used: list[str] = []

    class Adapter(torch.nn.Module):
        def __init__(self, **_kwargs: Any) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def to(self, *args: Any, **kwargs: Any) -> "Adapter":
            return self

    adapter = Adapter()
    payload = {
        "schema": "olmo-granite-selected-layer-training-checkpoint/v1",
        "label": "endpoint-primary-monotone-02048",
        "step": 2048,
        "dimensions": subject.DIMENSIONS,
        "mapping": "primary_monotone",
        "seed": subject.SEED,
        "objective": "pure_kl",
        "state_dict": adapter.state_dict(),
        **subject.FLAGS,
    }
    metadata = {"adapter_manifest": {"ok": True}}
    monkeypatch.setattr(subject, "stat_check", lambda _record: Path("checkpoint.pt"))
    expected_stat = {"path": "checkpoint.pt", "bytes": 1, "device": 1, "inode": 2, "mtime_ns": 3}
    monkeypatch.setattr(subject, "stat_identity", lambda _path: expected_stat)
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: payload)
    monkeypatch.setattr(subject, "check", lambda _record: Path("metadata.json"))
    monkeypatch.setattr(Path, "read_text", lambda _path: json.dumps(metadata))
    mods = {
        "selected_layer_training": type("Selected", (), {
            "mapped_adapter_class": staticmethod(lambda _base, mapping, _torch: used.append(mapping) or Adapter)
        }),
        "mesh_adapter": type("Mesh", (), {"PositionAwareAdapter": object}),
        "fit_probe": type("Fit", (), {"_manifest": staticmethod(lambda *_args: {"ok": True})}),
    }
    config = {
        "primary_monotone_checkpoint": {},
        "primary_monotone_metadata": {},
        "primary_mapping": list(range(40)),
    }
    loaded = subject.load_adapter(
        config, "primary_monotone", mods, torch, object(), expected_stat
    )
    assert isinstance(loaded, Adapter)
    assert used == ["primary_monotone"]


def test_source_load_is_stat_bracketed(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    source = torch.zeros(32, 4, 8192, dtype=torch.float32)
    payload = {
        "schema": "olmo-granite-selected-layer-source-capture/v1",
        "case_id": "case",
        "source_geometry": {"x": 1},
        "article_sha256": "a" * 64,
        "prefix_ids": [1, 2],
        "source": source,
    }
    identities = iter([{"inode": 1}, {"inode": 2}])
    monkeypatch.setattr(subject, "stat_check", lambda _record: Path("source.pt"))
    monkeypatch.setattr(subject, "stat_identity", lambda _path: next(identities))
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: payload)
    record = {
        "file": {}, "stat_identity": {"inode": 1}, "case_id": "case",
        "source_geometry": {"x": 1}, "article_sha256": "a" * 64,
        "prefix_ids_sha256": subject.canonical([1, 2]), "shape": list(source.shape),
        "dtype": str(source.dtype),
    }
    with pytest.raises(subject.EvaluationPhaseError, match="during load"):
        subject.load_source(record, torch)


def test_normalized_row_retains_native_and_four_controls() -> None:
    metric = {"metrics": {"kl_native_to_arm": 0.2, "nll_delta": 0.1}, "proof": {"suffix_only": True}}
    raw = {
        "case_id": "case", "article_sha256": "a" * 64,
        "arms": {
            "native_cached": {
                "metrics": {"kl_native_to_arm": 0.0, "nll_delta": 0.0},
                "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
                "prefix_trace": {}, "suffix_trace": {},
            },
            "mapped_correct_source": metric,
            "physical_source_zero": metric,
            "within_bucket_wrong_source": metric,
            "seeded_untrained": metric,
        },
    }
    row = subject.normalized_row(raw, "approximately-256")
    assert set(row["arms"]) == {
        "native_cached", "mapped_correct_source", "physical_source_zero",
        "within_bucket_wrong_source", "seeded_untrained",
    }
    assert row["arms"]["mapped_correct_source"]["evidence"]["proof"]["suffix_only"] is True


def test_cpu_to_cuda_manifest_ignores_only_device() -> None:
    row = {
        "name": "weight", "shape": [2], "count": 2, "dtype": "torch.float32",
        "device": "cpu", "native_sha256": "a" * 64, "finite": True,
    }
    expected_core = {"tensor_count": 1, "finite": True, "tensors": [row]}
    expected = expected_core | {"manifest_sha256": subject.canonical(expected_core)}
    observed_row = dict(row, device="cuda")
    observed_core = {"tensor_count": 1, "finite": True, "tensors": [observed_row]}
    observed = observed_core | {"manifest_sha256": subject.canonical(observed_core)}
    assert subject.same_manifest_after_cpu_to_cuda(expected, observed)
    bad_row = dict(observed_row, native_sha256="b" * 64)
    bad_core = {"tensor_count": 1, "finite": True, "tensors": [bad_row]}
    bad = bad_core | {"manifest_sha256": subject.canonical(bad_core)}
    assert not subject.same_manifest_after_cpu_to_cuda(expected, bad)


def test_candidate_execution_loads_mapping_matched_controls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded: list[str] = []
    evaluated: list[tuple[str, str]] = []

    class Adapter:
        def __init__(self, label: str) -> None:
            self.label = label

        def to(self, _device: str) -> "Adapter":
            return self

    class Cuda:
        @staticmethod
        def synchronize() -> None:
            return None

        @staticmethod
        def empty_cache() -> None:
            return None

    fake_torch = type("Torch", (), {"cuda": Cuda})
    monkeypatch.setattr(
        subject,
        "load_adapter",
        lambda _config, label, *_args: loaded.append(label) or Adapter(label),
    )
    monkeypatch.setattr(
        subject,
        "evaluate_candidate",
        lambda label, _adapter, control, *_args: evaluated.append(
            (label, control.label)
        )
        or {"label": label},
    )
    monkeypatch.setattr(
        subject,
        "write",
        lambda path, _value: {
            "path": str(path),
            "bytes": 1,
            "sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(subject, "append", lambda *_args: None)
    mods = {
        "fit_probe": type(
            "Fit",
            (),
            {
                "_manifest": staticmethod(
                    lambda _torch, _roster, adapter: {"label": adapter.label}
                ),
                "resource_row": staticmethod(lambda *_args: {}),
            },
        ),
        "resource_guard": object(),
    }
    config = {
        "normalized_depth_seeded_checkpoint": {"path": "depth-seed"},
        "primary_monotone_seeded_checkpoint": {"path": "primary-seed"},
    }
    inputs = {
        "checkpoint_stats": {
            "normalized_depth_checkpoint": {},
            "primary_monotone_checkpoint": {},
            "normalized_depth_seeded_checkpoint": {},
            "primary_monotone_seeded_checkpoint": {},
        }
    }
    results, controls = subject.evaluate_all_candidates(
        config,
        inputs,
        object(),
        {},
        tmp_path,
        mods,
        fake_torch,
        tmp_path / "resources.jsonl",
        object(),
    )
    assert loaded == [
        "normalized_depth_seeded",
        "normalized_depth",
        "primary_monotone_seeded",
        "primary_monotone",
    ]
    assert evaluated == [
        ("normalized_depth", "normalized_depth_seeded"),
        ("primary_monotone", "primary_monotone_seeded"),
    ]
    assert set(results) == set(subject.LABELS)
    assert controls["normalized_depth"]["mapping"] == "normalized_depth"
    assert controls["primary_monotone"]["mapping"] == "primary_monotone"
