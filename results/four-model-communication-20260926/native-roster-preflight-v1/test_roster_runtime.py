"""CPU tests for the one-model native roster runtime boundary."""

from __future__ import annotations

import ast
from collections.abc import Mapping
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("native_roster_runtime_tested", HERE / "roster_runtime.py")
assert SPEC is not None and SPEC.loader is not None
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": R.file_sha256(path)}


def _case(index: int) -> dict[str, Any]:
    case_id = f"fresh-{index:03d}"
    case = {
        "id": case_id,
        "split": "optimization" if index < 32 else "one_use_internal_validation",
        "category": ("comparison", "lookup", "prose", "relation")[index % 4],
        "record_count": (8, 16, 32)[index % 3],
        "instruction": "Use the document.",
        "document": "Original facts.",
        "counterfactual_document": "Changed facts.",
        "question": "Which color?",
        "answer": "amber",
        "counterfactual_answer": "azure",
    }
    return {
        "case_id": case_id,
        "split": case["split"],
        "category": case["category"],
        "record_count": case["record_count"],
        "case": case,
    }


def _files(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    generic = tmp_path / "generic.py"
    generic.write_text("VALUE = 1\n")
    payload = {"schema": "test", "parity_cases": [_case(i) for i in range(4)],
               "cases": [_case(i) for i in range(64)]}
    data = tmp_path / "data.json"
    data.write_text(json.dumps(payload))
    manifest_value = {"models": {alias: {} for alias in R.ROSTER}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(manifest_value))
    code = {name: _binding(generic) for name in R.CODE_KEYS}
    code["roster_runtime"] = _binding(HERE / "roster_runtime.py")
    protocol = {
        "schema": R.SCHEMA,
        "seed": 2_026_093_003,
        "models": list(R.ROSTER),
        "checkpoint_load_dtype": "float16",
        "execution_dtype": "float32",
        "attention": "eager",
        "maximum_prefix_tokens": 1536,
        "maximum_total_tokens": 2048,
        "code": code,
        "manifest": _binding(manifest),
        "data": _binding(data),
        "cuda": {"device": "cuda:0", "gpu_uuid": "GPU-test", "allocator_limit_bytes": 1},
        "phases": R.PHASES,
        "quality_certified": False,
        "training_authorized": False,
        "promotion_allowed": False,
        "worker_id": "gh200",
        "assigned_aliases": ["qwen3", "phi3"],
    }
    return protocol, payload, manifest_value


class FakeTokenizer:
    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [ord(value) for value in text]


class FakeParameter:
    requires_grad = False


class FakeModel:
    training = False

    def __init__(self) -> None:
        self.value = torch.tensor([1.0, 2.0], dtype=torch.float32)

    @staticmethod
    def parameters() -> Any:
        return iter((FakeParameter(),))

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"weight": self.value}


class FakeRuntime:
    def __init__(self, alias: str) -> None:
        self.alias = alias
        self.identity = f"frozen/{alias}@revision"
        self.model = FakeModel()
        self.tokenizer = FakeTokenizer()
        self.primary_eos_id = 9
        self.eos_ids = {9, 10}
        self.trace: list[dict[str, Any]] = []
        self.last_answer_evidence: dict[str, Any] | None = None
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None

    def render(self, _case: dict[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        prefix = "C:" if counterfactual else "O:"
        suffix = "Q:"
        return {
            "prefix": prefix,
            "suffix": suffix,
            "empty": "E:",
            "prefix_ids": self.tokenizer.encode(prefix, add_special_tokens=False),
            "suffix_ids": self.tokenizer.encode(suffix, add_special_tokens=False),
            "empty_ids": self.tokenizer.encode("E:", add_special_tokens=False),
        }


class FakeEvaluation:
    def __init__(self, *, mutate_at: int | None = None, fail_at: int | None = None) -> None:
        self.calls = 0
        self.mutate_at = mutate_at
        self.fail_at = fail_at

    def evaluate_direction(
        self,
        _torch: Any,
        runtime: FakeRuntime,
        _campaign: Any,
        _case: dict[str, Any],
        *,
        counterfactual: bool,
        execution_id: str,
    ) -> dict[str, Any]:
        self.calls += 1
        if self.fail_at == self.calls:
            raise RuntimeError("synthetic evaluation failure")
        if self.mutate_at == self.calls:
            runtime.model.value[0] = 7.0
        runtime.last_answer_evidence = {
            "accepted_eos_ids": [9, 10],
            "primary_eos_id": 9,
            "stop_token_id": 9,
            "primary_eos_match": True,
            "generated_token_ids_including_stop": [7, 9],
        }
        return {
            "variant": "counterfactual" if counterfactual else "original",
            "execution_id": execution_id,
            "teacher_exact_eos": True,
            "greedy_exact_answer": True,
            "terminated": True,
            "exact_eos": True,
            "forward_count": 2,
            "quality_certified": False,
            "promotion_allowed": False,
        }


def _install_fakes(monkeypatch: pytest.MonkeyPatch, evaluation: FakeEvaluation) -> list[str]:
    cleanup: list[str] = []
    monkeypatch.setattr(R, "_runtime_modules", lambda _protocol: (torch, object(), (object(), evaluation)))
    monkeypatch.setattr(
        R, "_build_runtime",
        lambda _torch, _transformers, _rendering, _manifest, alias, _device: FakeRuntime(alias),
    )

    def final_cleanup(_torch: Any, _runtime: Any) -> dict[str, Any]:
        cleanup.append("called")
        return {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}

    monkeypatch.setattr(R, "_final_cleanup", final_cleanup)
    monkeypatch.setattr(R, "_direction_cleanup", lambda _torch, runtime: runtime.trace.clear())
    monkeypatch.setattr(R, "_validate_execution_domain", lambda _torch, _model: None)
    return cleanup


@pytest.mark.parametrize(
    ("phase", "alias", "cases", "directions"),
    [("parity", "phi3", 4, 8), ("evaluation", "granite", 64, 128)],
)
def test_evaluate_model_writes_complete_immutable_native_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    alias: str,
    cases: int,
    directions: int,
) -> None:
    protocol, payload, _manifest = _files(tmp_path)
    evaluation = FakeEvaluation()
    cleanup = _install_fakes(monkeypatch, evaluation)
    output = tmp_path / "output"
    output.mkdir()
    progress: list[Mapping[str, Any]] = []

    result = R.evaluate_model(protocol, payload, alias, phase, output, progress.append)

    assert result["schema"] == R.RESULT_SCHEMA
    assert result["phase"] == phase and result["alias"] == alias
    assert result["cases"] == cases and result["directions"] == directions
    assert result["forward_count"] == directions * 2
    assert result["checkpoint_load_dtype"] == "float16"
    assert result["execution_dtype"] == "float32"
    assert result["recipient_unchanged"] is True
    assert result["adapter_loaded"] is False and result["source_model_loaded"] is False
    assert result["training_performed"] is False
    assert result["final_cleanup"]["strict_zero"] is True
    assert cleanup == ["called"]
    assert evaluation.calls == directions and len(progress) == directions
    assert progress[-1]["completed_directions"] == directions
    for name in ("render_preflight", "parameter_before", "parameter_after", "measurements"):
        assert R.check_binding(result[name]).is_file()
    rows = [json.loads(line) for line in (output / "measurements.jsonl").read_text().splitlines()]
    assert len(rows) == directions
    assert {row["model_id"] for row in rows} == {alias}
    assert [row["variant"] for row in rows[:2]] == list(R.VARIANTS)
    assert all(row["greedy_primary_eos"] is True and row["stop_token_id"] == 9 for row in rows)
    assert all(row["generated_token_ids_including_stop"] == [7, 9] for row in rows)
    geometry = json.loads((output / "render-preflight.json").read_text())
    assert len(geometry) == cases
    assert all(
        set(value) == {*R.VARIANTS, "paired_geometry"} for value in geometry.values()
    )
    assert all(value["paired_geometry"]["cache_control_compatible"] for value in geometry.values())


def test_parameter_mutation_fails_closed_and_still_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, payload, _manifest = _files(tmp_path)
    cleanup = _install_fakes(monkeypatch, FakeEvaluation(mutate_at=8))
    output = tmp_path / "output"
    output.mkdir()

    with pytest.raises(R.RosterRuntimeError, match="frozen native model changed"):
        R.evaluate_model(protocol, payload, "phi3", "parity", output)

    assert cleanup == ["called"]
    assert (output / "parameter-after.json").is_file()


def test_primary_evaluation_error_is_preserved_after_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, payload, _manifest = _files(tmp_path)
    cleanup = _install_fakes(monkeypatch, FakeEvaluation(fail_at=2))
    output = tmp_path / "output"
    output.mkdir()

    with pytest.raises(RuntimeError, match="synthetic evaluation failure"):
        R.evaluate_model(protocol, payload, "phi3", "parity", output)

    assert cleanup == ["called"]


def test_protocol_and_bound_payload_fail_closed_before_runtime(
    tmp_path: Path,
) -> None:
    protocol, payload, _manifest = _files(tmp_path)
    protocol["execution_dtype"] = "float16"
    with pytest.raises(R.RosterRuntimeError, match="protocol changed"):
        R.evaluate_model(protocol, payload, "phi3", "parity", tmp_path)

    protocol["execution_dtype"] = "float32"
    changed = dict(payload)
    changed["schema"] = "changed"
    with pytest.raises(R.RosterRuntimeError, match="bound payload"):
        R.evaluate_model(protocol, changed, "phi3", "parity", tmp_path)


def test_streaming_parameter_manifest_detects_nonfinite_values() -> None:
    model = FakeModel()
    finite = R.parameter_manifest(torch, model)
    assert finite["finite"] is True
    assert finite["tensor_count"] == 1
    assert finite["tensors"][0]["dtype"] == "torch.float32"
    model.value[0] = float("nan")
    assert R.parameter_manifest(torch, model)["finite"] is False


def test_execution_domain_rejects_non_cuda_or_non_fp32_state() -> None:
    with pytest.raises(R.RosterRuntimeError, match="FP32 on CUDA"):
        R._validate_execution_domain(torch, FakeModel())


def _artifact_spec(snapshot: Path, revision: str, content: bytes) -> dict[str, Any]:
    record = {
        "path": "config.json",
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    artifact = {
        "schema_version": "mesh-model-artifacts/v1",
        "identity": f"org/model@{revision}",
        "model_type": "fixture",
        "files": [record],
        "total_bytes": len(content),
    }
    artifact["manifest_sha256"] = R.canonical_sha256(artifact)
    return {
        "path": str(snapshot),
        "repo": "org/model",
        "revision": revision,
        "identity": f"org/model@{revision}",
        "model_type": "fixture",
        "artifact_manifest": artifact,
    }


def test_model_spec_accepts_huggingface_snapshot_blob_symlink(tmp_path: Path) -> None:
    revision = "frozen-revision"
    repository = tmp_path / "models--org--model"
    snapshot = repository / "snapshots" / revision
    blobs = repository / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    content = b'{"model_type":"fixture"}\n'
    blob = blobs / hashlib.sha256(content).hexdigest()
    blob.write_bytes(content)
    (snapshot / "config.json").symlink_to(blob)

    R._verify_model_spec(_artifact_spec(snapshot, revision, content))


def test_model_spec_rejects_snapshot_symlink_outside_repository_blobs(
    tmp_path: Path,
) -> None:
    revision = "frozen-revision"
    repository = tmp_path / "models--org--model"
    snapshot = repository / "snapshots" / revision
    blobs = repository / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    content = b'{"model_type":"fixture"}\n'
    outside = tmp_path / "external-config.json"
    outside.write_bytes(content)
    (snapshot / "config.json").symlink_to(outside)

    with pytest.raises(R.RosterRuntimeError, match="path inventory"):
        R._verify_model_spec(_artifact_spec(snapshot, revision, content))


def test_native_answer_copy_retains_frozen_modelruntime_generation_semantics() -> None:
    campaign_path = (
        HERE.parents[2] / "research/router/research/real_kv_transfer/mesh_campaign.py"
    )
    campaign_tree = ast.parse(campaign_path.read_text())
    runtime_tree = ast.parse((HERE / "roster_runtime.py").read_text())

    def answer_source(tree: ast.Module, class_name: str) -> str:
        class_node = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        answer = next(
            node for node in class_node.body
            if isinstance(node, ast.FunctionDef) and node.name == "answer"
        )
        return ast.unparse(answer)

    for source in (
        answer_source(campaign_tree, "ModelRuntime"),
        answer_source(runtime_tree, "NativeRuntime"),
    ):
        assert "prefix_ids" in source and "suffix_ids" in source
        assert "use_cache=True" in source and "logits_to_keep=1" in source
        assert "past_key_values=output.past_key_values" in source
        assert "if value in self.eos_ids" in source
        assert "tokens.append(value)" in source
