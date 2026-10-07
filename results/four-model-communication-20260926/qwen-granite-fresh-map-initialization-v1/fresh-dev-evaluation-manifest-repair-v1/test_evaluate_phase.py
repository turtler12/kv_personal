from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
TRAINING = STUDY / "matched-training-v1"


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fresh_dev_evaluate_phase", HERE / "evaluate_phase.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_path(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_fresh_endpoint_and_route_contract() -> None:
    module = load()
    assert module.LABELS == (
        "fresh_normalized_depth_endpoint_00960",
        "fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960",
    )
    assert module.MAPPINGS[module.LABELS[0]] == [
        int(round(i * 35 / 39)) for i in range(40)
    ]
    assert module.MAPPINGS[module.LABELS[1]] == module.DIRECT_MAP
    assert (
        module.canonical(module.MAPPINGS[module.LABELS[0]])
        == module.NORMALIZED_MAP_SHA256
    )
    assert (
        module.canonical(module.MAPPINGS[module.LABELS[1]]) == module.DIRECT_MAP_SHA256
    )
    assert module.TIMEOUT == 600 and module.INNER_TIMEOUT == 480
    assert "exact_map_initializer" in module.HELPERS


def test_actual_accepted_paired_training_matches_endpoint_contract() -> None:
    module = load()
    acceptance = json.loads(
        (TRAINING / "training-independent-acceptance-v1.json").read_text()
    )
    result = json.loads((TRAINING / "training-result-v1.json").read_text())
    physical = json.loads((TRAINING / "training-physical-closure-v1.json").read_text())
    assert acceptance["verdict"] == (
        "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
    )
    assert result["arms"] == [module.CONTROL, module.TREATMENT]
    assert result["updates_per_arm"] == 960
    assert result["total_updates"] == 1920
    assert result["endpoints_written"] == result["new_endpoint_hashes"] == 2
    assert physical["verdict"] == (
        "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
    )
    assert physical["new_endpoint_files_hashed_by_collector"] == 0
    assert physical["new_endpoint_files_statted"] == 2
    for label, arm in zip(module.LABELS, result["arms"], strict=True):
        endpoint = result["arm_results"][arm]["endpoint"]
        assert endpoint["metadata"]["path"].endswith(
            f"adapter-endpoint-{arm}-00960.json"
        )
        assert endpoint["checkpoint"]["path"].endswith(
            f"adapter-endpoint-{arm}-00960.pt"
        )
        assert label == f"{arm}_endpoint_00960"


def test_actual_proposal_review_contract_has_no_invented_gpu_field() -> None:
    review = json.loads((STUDY / "proposal-independent-review-v1.json").read_text())
    assert review["schema"] == "fresh-map-initialization-proposal-independent-review/v1"
    assert review["verdict"] == "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
    assert review["approved"] is True
    assert review["gpu_launched"] is False
    assert review["payload_created"] is False
    assert "gpu_authorized_by_this_receipt" not in review


class BaseAdapter(torch.nn.Module):
    def __init__(self, **_dimensions: Any) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(3, 3))
        self.register_buffer(
            "selected",
            torch.tensor(
                [int(round(i * 35 / 39)) for i in range(40)], dtype=torch.int64
            ),
        )

    def to(self, *_args: Any, **_kwargs: Any) -> "BaseAdapter":
        return self


class ExactInitializer:
    NORMALIZED_ARM = "fresh_normalized_depth"
    DIRECT_ARM = "fresh_evaluated_direct_primary_monotone_2ff7d727"

    @staticmethod
    def exact_mapped_adapter_class(
        base_class: Any, *, arm: str, route: list[int], torch: Any
    ) -> Any:
        class Exact(base_class):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(**kwargs)
                self.selected.copy_(torch.tensor(route, dtype=torch.int64))
                self._selected_layer_arm = arm

        return Exact


def _seed_modules() -> dict[str, Any]:
    return {
        "mesh_adapter": SimpleNamespace(PositionAwareAdapter=BaseAdapter),
        "exact_map_initializer": ExactInitializer,
        "fit_probe": SimpleNamespace(
            _manifest=lambda _torch, _roster, adapter: {
                "selected": adapter.selected.tolist(),
                "weight": adapter.weight.detach().tolist(),
            }
        ),
    }


def test_seeded_controls_are_checkpoint_free_byte_identical_and_route_matched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load()
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _seed: None)
    controls = [
        module.construct_seeded_route_control(label, _seed_modules(), torch, object())
        for label in module.LABELS
    ]
    assert (
        controls[0]._evaluation_floating_digest
        == controls[1]._evaluation_floating_digest
    )
    assert controls[0].selected.tolist() == module.NORMALIZED_MAP
    assert controls[1].selected.tolist() == module.DIRECT_MAP
    assert controls[0].selected.tolist() != controls[1].selected.tolist()
    assert all(
        not parameter.requires_grad
        for control in controls
        for parameter in control.parameters()
    )
    assert all(not control.training for control in controls)


def test_seeded_control_rejects_unknown_route() -> None:
    module = load()
    with pytest.raises(
        module.EvaluationPhaseError, match="unknown seeded-control route"
    ):
        module.construct_seeded_route_control(
            "primary_monotone", _seed_modules(), torch, object()
        )


class FakeArray:
    def __init__(self, value: int) -> None:
        self.value = value

    def tobytes(self) -> bytes:
        return self.value.to_bytes(4, "little")


class FakeTensor:
    shape = (1, 64, 49159)
    ndim = 3
    dtype = "torch.float32"

    def __init__(self, value: int) -> None:
        self.value = value

    def detach(self) -> "FakeTensor":
        return self

    def to(self, **_kwargs: Any) -> "FakeTensor":
        return self

    def contiguous(self) -> "FakeTensor":
        return self

    def numel(self) -> int:
        return 64 * 49159

    def element_size(self) -> int:
        return 4

    def view(self, _dtype: Any) -> "FakeTensor":
        return self

    def numpy(self) -> FakeArray:
        return FakeArray(self.value)


class FakeFinite:
    def all(self) -> bool:
        return True


class FakeCuda:
    @staticmethod
    def synchronize() -> None:
        return None

    @staticmethod
    def empty_cache() -> None:
        return None


class FakeTorch:
    float32 = object()
    uint8 = object()
    cuda = FakeCuda()

    @staticmethod
    def isfinite(_tensor: Any) -> FakeFinite:
        return FakeFinite()


class FakeRuntime:
    def __init__(self) -> None:
        self.model = SimpleNamespace(config=SimpleNamespace(vocab_size=49159))
        self.trace = [{"purpose": "frozen_native_full"}]


def _native_modules() -> dict[str, Any]:
    counter = iter(range(64))
    return {
        "fit_probe": SimpleNamespace(
            _render=lambda _runtime, case, _rendering: {
                "prefix_ids": [1, 2],
                "continuation_ids": list(range(64)),
                "target_ids": list(range(64)),
                "case": case,
            }
        ),
        "mesh_rendering": object(),
        "transfer_runtime": SimpleNamespace(
            continuation_logits=lambda _runtime, _rendered, purpose: FakeTensor(
                next(counter)
            )
        ),
        "continuation_scoring": SimpleNamespace(
            validate_execution=lambda *_args, **_kwargs: {"passed": True}
        ),
    }


def test_native_bank_is_ram_only_exact_size_and_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load()
    monkeypatch.setattr(
        module, "resource_row", lambda _config, _torch, stage: {"stage": stage}
    )
    cases = [{"id": f"case-{i:02d}", "article_sha256": f"{i:064x}"} for i in range(64)]
    result = module.native_references(
        {"tensor_budget": {"native_reference_cpu_bytes_maximum": 1 << 30}},
        {"dev": cases},
        FakeRuntime(),
        tmp_path,
        _native_modules(),
        FakeTorch(),
        tmp_path / "resources.jsonl",
    )
    assert result["resident_bytes"] == 805_421_056
    assert len(result["rows"]) == 64
    assert not list(tmp_path.glob("*.pt"))
    manifest = json.loads((tmp_path / "references.json").read_text())
    frozen = json.loads((tmp_path / "NATIVE-REFERENCES-FROZEN.json").read_text())
    assert manifest["tensor_files"] == manifest["tensor_file_hashes"] == 0
    assert manifest["persisted_tensor_bytes"] == 0
    assert frozen["candidate_evaluation_observed"] is False
    assert sum(1 for _ in (tmp_path / "resources.jsonl").open()) == 64


def test_native_bank_rejects_cpu_cap_below_exact_residency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load()
    monkeypatch.setattr(
        module, "resource_row", lambda _config, _torch, stage: {"stage": stage}
    )
    cases = [{"id": f"case-{i:02d}", "article_sha256": f"{i:064x}"} for i in range(64)]
    with pytest.raises(module.EvaluationPhaseError, match="CPU bank exceeded"):
        module.native_references(
            {"tensor_budget": {"native_reference_cpu_bytes_maximum": 805_421_055}},
            {"dev": cases},
            FakeRuntime(),
            tmp_path,
            _native_modules(),
            FakeTorch(),
            tmp_path / "resources.jsonl",
        )
    assert not list(tmp_path.glob("*.pt"))


def test_normalized_row_enforces_native_parity() -> None:
    module = load()
    arms = {
        "native_cached": {
            "parity": {
                "passed": True,
                "kl": 0.0,
                "nll_delta": 0.0,
                "argmax_matches": 64,
            },
            "metrics": {"kl_native_to_arm": 0.0, "nll_delta": 0.0},
        }
    }
    for name in (
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    ):
        arms[name] = {"metrics": {"kl_native_to_arm": 1.0, "nll_delta": 0.5}}
    raw = {"case_id": "x", "article_sha256": "a" * 64, "arms": arms}
    assert (
        module.normalized_row(raw, "approximately-256")["arms"][
            "mapped_correct_source"
        ]["kl"]
        == 1.0
    )
    arms["native_cached"]["parity"]["argmax_matches"] = 63
    with pytest.raises(module.EvaluationPhaseError, match="native parity"):
        module.normalized_row(raw, "approximately-256")


def test_source_has_no_disk_native_serialization_or_old_checkpoint_contract() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    assert "torch.save" not in source
    assert "seeded_untrained_checkpoint" not in source
    assert "endpoint_03456" not in source
    assert '"resource_rows": 199' in source
    assert '"native_reference_file_hashes": 0' in source


def test_load_adapter_uses_exact_stage1_manifest_domain_and_rejects_tampering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load()
    torch = pytest.importorskip("torch")
    label = module.LABELS[0]
    route = module.MAPPINGS[label]
    checkpoint_key = f"{label}_checkpoint"
    metadata_key = f"{label}_metadata"
    checkpoint = {"path": "/accepted/endpoint.pt", "bytes": 10, "sha256": "a" * 64}
    checkpoint_stat = {
        "path": checkpoint["path"],
        "bytes": checkpoint["bytes"],
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
        "mode": 0o100444,
    }
    config = {
        checkpoint_key: checkpoint,
        metadata_key: {
            "path": "/accepted/endpoint.json",
            "bytes": 20,
            "sha256": "b" * 64,
        },
    }

    class TinyAdapter(torch.nn.Module):
        def __init__(self, **_dimensions: Any) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.tensor([[1.25, -2.5]], dtype=torch.float32)
            )
            self.register_buffer("selected", torch.tensor(route, dtype=torch.int64))

        def to(self, *_args: Any, **_kwargs: Any) -> "TinyAdapter":
            return self

    adapter = TinyAdapter()
    state = {
        name: value.detach().clone() for name, value in adapter.state_dict().items()
    }
    manifest = module.stage1_state_manifest(adapter, torch)
    initialization = {"rows": [], "sha256": module.canonical([])}
    payload: dict[str, Any] = {
        "schema": "qwen-granite-fresh-map-initialization-training-checkpoint/v1",
        "label": label,
        "arm": module.CONTROL,
        "mapping_sha256": module.NORMALIZED_MAP_SHA256,
        "step": 960,
        "state_dict": state,
        "adapter_manifest": manifest,
        "initialization_manifest": initialization,
        "optimizer_steps": 960,
        "fresh_optimizer": True,
        **module.FLAGS,
    }
    metadata: dict[str, Any] = {
        "schema": "qwen-granite-fresh-map-initialization-training-endpoint/v1",
        "label": label,
        "arm": module.CONTROL,
        "step": 960,
        "checkpoint": checkpoint,
        "checkpoint_stat_identity": checkpoint_stat,
        "adapter_manifest": manifest,
        "initialization_manifest": initialization,
        "new_endpoint_hashes": 1,
        "historical_tensor_files_hashed": 0,
        **module.FLAGS,
    }
    anchors = {
        "files": [checkpoint_stat, {**checkpoint_stat, "path": "/accepted/direct.pt"}]
    }

    def read_bound(_config: Any, name: str) -> dict[str, Any]:
        return anchors if name == "checkpoint_stat_identities" else metadata

    monkeypatch.setattr(module, "read_bound", read_bound)
    monkeypatch.setattr(module, "torch_load_statted", lambda *_args: payload)
    mods = {
        "mesh_adapter": type("Mesh", (), {"PositionAwareAdapter": TinyAdapter}),
        "exact_map_initializer": type(
            "Exact",
            (),
            {
                "exact_mapped_adapter_class": staticmethod(
                    lambda *_args, **_kwargs: TinyAdapter
                )
            },
        ),
        "fit_probe": type(
            "Fit", (), {"_manifest": staticmethod(lambda *_args: {"wrong": "domain"})}
        ),
    }
    loaded = module.load_adapter(config, label, mods, torch, object())
    assert module.stage1_state_manifest(loaded, torch) == manifest

    payload["adapter_manifest"] = {"rows": [], "sha256": module.canonical([])}
    with pytest.raises(module.EvaluationPhaseError, match="endpoint metadata"):
        module.load_adapter(config, label, mods, torch, object())
    payload["adapter_manifest"] = manifest
    metadata["adapter_manifest"] = {"rows": [], "sha256": module.canonical([])}
    with pytest.raises(module.EvaluationPhaseError, match="endpoint metadata"):
        module.load_adapter(config, label, mods, torch, object())
    metadata["adapter_manifest"] = manifest
    payload["state_dict"] = {**state, "weight": torch.tensor([[9.0, -2.5]])}
    with pytest.raises(module.EvaluationPhaseError, match="endpoint metadata"):
        module.load_adapter(config, label, mods, torch, object())


def test_stage1_manifest_arithmetic_is_bound_to_accepted_driver() -> None:
    module = load()
    accepted_path = STUDY / "workspace-cleanup-retry-v1/initialize_screen.py"
    raw = accepted_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == module.ACCEPTED_STAGE1_DRIVER_SHA256
    accepted = load_path(accepted_path, "accepted_stage1_manifest_source")

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([[1.5, -0.25]]))
            self.register_buffer("selected", torch.tensor([0, 2], dtype=torch.int64))

    adapter = Tiny()
    assert module.stage1_state_manifest(adapter, torch) == accepted.state_manifest(
        adapter, torch
    )
