from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("endpoint_stage", HERE / "endpoint_stage.py")
assert spec and spec.loader
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def binding(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size}


class Adapter(torch.nn.Module):
    def __init__(self, role: str) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
        self.role = role


class Runtime:
    def __init__(self) -> None:
        self.model = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
        self.device = torch.device("cpu")

    @staticmethod
    def sync() -> None:
        return None


class Device:
    cleanup_calls = 0

    def __init__(self, *, cleanup=0) -> None:
        self.cleanup_bytes = cleanup

    @staticmethod
    def build_runtime(*_args):
        return Runtime()

    @staticmethod
    def parameter_manifest(_torch, value):
        role = getattr(value, "role", "recipient")
        return {"role": role, "state": 1}

    def cleanup(self, *_args, **_kwargs):
        type(self).cleanup_calls += 1
        return {"allocated_after_cublas_clear": self.cleanup_bytes, "reserved_after_cleanup": 0}


def prepared():
    return {
        "prepared_sha256": "p",
        "pairs": [{"variants": {
            "original": {"target_geometry": {"prefix_ids": {"count": 10}}},
            "counterfactual": {"target_geometry": {"prefix_ids": {"count": 10}}},
        }} for _ in range(29)],
    }


def run_fixture(tmp_path: Path, *, cleanup=0, measure_error=False, hook_error=False):
    Device.cleanup_calls = 0
    output = tmp_path / "diagnostic"
    output.mkdir()
    checkpoints = {}
    results = {}
    adapters = {"rank1": Adapter("rank1"), "rank4": Adapter("rank4")}
    for role in S.ROLES:
        checkpoint = tmp_path / f"{role}.pt"
        checkpoint.write_bytes(role.encode())
        checkpoints[role] = binding(checkpoint)
        result = {
            "schema": ("paired-source-coverage-training-stage-result/v1" if role == "rank1"
                       else "paired-source-ranking-strength-training-stage-result/v1"),
            "arm": "broad" if role == "rank1" else "rank4", "updates": 116,
            "quality_certified": False, "promotion_allowed": False,
            "source_identity": "source", "target_identity": "target",
            "parent_checkpoint_sha256": S.__dict__.get("PARENT_SHA256",
                "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"),
            "prepared_sha256": "p", "capture_manifest_sha256": "m",
            "checkpoint": {**checkpoints[role], "step": 116,
                           "source_identity": "source", "target_identity": "target",
                           "state_manifest": {"role": role, "state": 1}},
            "adapter": {"dtype": "torch.float32", "device": "cuda:0", "finite": True,
                        "state_manifest": {"role": role, "state": 1}},
        }
        path = tmp_path / f"{role}-result.json"
        path.write_text(json.dumps(result))
        results[role] = binding(path)
    margin = tmp_path / "rank1-margins.jsonl"
    margin.write_text("".join(json.dumps({"row": index}) + "\n" for index in range(58)))
    manifest = tmp_path / "captures.json"
    manifest.write_text("{}")
    audit = {}

    class Coverage:
        @staticmethod
        def _validate_recipient_runtime(runtime):
            assert isinstance(runtime, Runtime)

        @staticmethod
        def _load_pairs(*_args):
            return [SimpleNamespace() for _ in range(29)], {"manifest_sha256": "m"}

        @staticmethod
        def _audit_state():
            audit.update({
                "forward_calls": 0, "teacher_training_calls": 0,
                "mapped_training_calls": 0, "mapped_evaluation_calls": 0,
                "native_evaluation_calls": 0, "cached_gradient_calls": 0,
                "cached_evaluation_calls": 0, "uncached_calls": 0,
                "maximum_cache_tokens": 0, "cache_connected_tensors": 0,
                "cache_total_tensors": 0,
            })
            return audit

        @staticmethod
        def _pair_runtime(*_args):
            return SimpleNamespace(audit=audit)

    class Handle:
        removed = 0

        def __init__(self, fail=False):
            self.fail = fail

        def remove(self):
            Handle.removed += 1
            if self.fail:
                raise RuntimeError("hook removal")

    Handle.removed = 0
    handles = (Handle(hook_error), Handle())

    class Pilot:
        @staticmethod
        def _install_forward_audit(*_args):
            return handles

    class Campaign:
        @staticmethod
        def load_adapter(path, *_args, **_kwargs):
            role = Path(path).stem
            return adapters[role], {"schema": "mesh-directed-adapter/v2", "step": 116}

    class Diagnostic:
        @staticmethod
        def _measure_endpoint(_torch, _base, bridge, _adapter, _pairs, role):
            if measure_error:
                raise RuntimeError("measurement")
            bridge.audit.update({
                "forward_calls": bridge.audit["forward_calls"] + 174,
                "teacher_training_calls": bridge.audit["teacher_training_calls"] + 58,
                "mapped_evaluation_calls": bridge.audit["mapped_evaluation_calls"] + 116,
                "cached_evaluation_calls": bridge.audit["cached_evaluation_calls"] + 116,
                "uncached_calls": bridge.audit["uncached_calls"] + 58,
                "maximum_cache_tokens": 10,
            })
            return [{
                "checkpoint_role": role, "case_id": f"case-{index // 2}",
                "category": "lookup", "variant": "original" if index % 2 == 0 else "counterfactual",
                "answer_tokens_including_eos": 2, "own_nll": 1.0,
                "crossed_nll": 2.0, "margin": 1.0, "teacher_kl": 0.1,
            } for index in range(58)]

        @staticmethod
        def _replay_rank1(measured, frozen, tolerance):
            assert len(measured) == len(frozen) == 58 and tolerance == 1e-5

    core = {"pair_train": object(), "mesh_campaign": Campaign()}
    endpoints = {role: {"checkpoint": checkpoints[role], "result": results[role]} for role in S.ROLES}
    result = S.run_endpoint_stage(
        output, {}, core, Device(cleanup=cleanup), Pilot(), prepared(), manifest,
        endpoints, binding(margin), coverage_stage=Coverage,
        endpoint_diagnostic=Diagnostic,
    )
    return result, output, Handle


def test_real_stage_boundary_enforces_exact_forward_inventory_and_cleanup(tmp_path) -> None:
    result, output, handle = run_fixture(tmp_path)
    assert result["total_diagnostic_forwards"] == 348
    assert result["total_study_forwards_including_rank4_training"] == 1160
    assert result["forward_audit"]["mapped_evaluation_calls"] == 232
    assert result["final_cleanup"] == {
        "allocated_after_cublas_clear": 0, "reserved_after_cleanup": 0,
    }
    assert len((output / "endpoint-diagnostic.jsonl").read_text().splitlines()) == 116
    assert result["rows_file"] == binding(output / "endpoint-diagnostic.jsonl")
    assert handle.removed == 2


def test_nonzero_final_cleanup_rejects_stage(tmp_path) -> None:
    with pytest.raises(S.EndpointStageError, match="retained CUDA"):
        run_fixture(tmp_path, cleanup=1)
    assert Device.cleanup_calls == 1


def test_primary_hook_and_cleanup_failures_are_combined_and_all_hooks_run(tmp_path) -> None:
    with pytest.raises(S.EndpointStageError) as caught:
        run_fixture(tmp_path, cleanup=1, measure_error=True, hook_error=True)
    message = str(caught.value)
    assert "measurement" in message
    assert "hook removal" in message
    assert "retained CUDA" in message
    assert Device.cleanup_calls == 1


def test_rank1_checkpoint_role_must_resolve_to_broad_lineage(tmp_path) -> None:
    # The focused helper rejects a rank1-labelled stage result instead of silently
    # treating the diagnostic role as the historical training arm.
    checkpoint = tmp_path / "rank1.pt"
    checkpoint.write_bytes(b"rank1")
    adapter = Adapter("rank1")
    bad = {
        "schema": "paired-source-coverage-training-stage-result/v1",
        "arm": "rank1", "updates": 116, "quality_certified": False,
        "promotion_allowed": False, "source_identity": "s", "target_identity": "t",
        "parent_checkpoint_sha256": "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137",
        "checkpoint": {**binding(checkpoint), "step": 116,
                       "source_identity": "s", "target_identity": "t",
                       "state_manifest": {"role": "rank1", "state": 1}},
        "adapter": {"dtype": "torch.float32", "device": "cuda:0", "finite": True,
                    "state_manifest": {"role": "rank1", "state": 1}},
    }
    campaign = SimpleNamespace(load_adapter=lambda *_args, **_kwargs: (
        adapter, {"schema": "mesh-directed-adapter/v2", "step": 116}
    ))
    with pytest.raises(S.EndpointStageError, match="lineage"):
        S._checkpoint_evidence(
            torch, Device(), campaign, checkpoint, binding(checkpoint), bad, "rank1"
        )
