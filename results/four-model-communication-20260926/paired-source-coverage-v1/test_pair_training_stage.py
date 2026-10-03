"""CPU integration tests for the paired-source production training bridge."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


TRAIN = _load("paired_stage_train", "pair_train.py")
STAGE = _load("paired_stage_test", "pair_training_stage.py")


class FakeAlignment:
    def to(self, _device: Any) -> "FakeAlignment":
        return self


class FakeCache:
    def __init__(self, content: torch.Tensor) -> None:
        self.content = content

    def get_seq_length(self) -> int:
        return int(self.content.shape[-2])


class TinyAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.register_buffer("y_scale", torch.ones((1, 1, 1), dtype=torch.float32))


class TinyReceiver(torch.nn.Module):
    def __init__(self, runtime: Any) -> None:
        super().__init__()
        self.coefficient = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.runtime = runtime

    def forward(
        self, *, input_ids: torch.Tensor, past_key_values: Any = None,
        use_cache: bool, logits_to_keep: int,
    ) -> Any:
        purpose = self.runtime._forward_purpose
        audit = self.runtime.audit
        audit["forward_calls"] += 1
        if purpose == "training_supervision":
            audit["teacher_training_calls"] += 1
            audit["uncached_calls"] += 1
            score = self.coefficient * 0
            returned_cache = FakeCache(torch.zeros((1, 2, 1)))
            cache_length = 0
        else:
            assert isinstance(past_key_values, FakeCache)
            score = past_key_values.content.mean() + self.coefficient * 0
            returned_cache = past_key_values
            cache_length = past_key_values.get_seq_length()
            if torch.is_grad_enabled():
                audit["mapped_training_calls"] += 1
                audit["cached_gradient_calls"] += 1
                audit["cache_connected_tensors"] += 64
                audit["cache_total_tensors"] += 64
            else:
                audit["mapped_evaluation_calls"] += 1
                audit["cached_evaluation_calls"] += 1
        audit["maximum_cache_tokens"] = max(audit["maximum_cache_tokens"], cache_length)
        logits = torch.stack((-score, score, score * 0, score * 0 - 0.25))
        logits = logits.reshape(1, 1, 4).repeat(1, logits_to_keep, 1)
        self.runtime.trace.append({
            "cache_present": past_key_values is not None,
            "cache_seq_length": cache_length,
            "input_tokens": int(input_ids.shape[-1]),
            "input_ids_sha256": _digest(input_ids.detach().cpu().tolist()),
            "prefix_tokens_forwarded": 0,
            "used_native_prefix": False,
            "generated_native_prefix": False,
            "purpose": purpose,
        })
        return SimpleNamespace(logits=logits, past_key_values=returned_cache)


class FakeRuntime:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.identity = STAGE.TARGET_IDENTITY
        self.primary_eos_id = 3
        self.trace: list[dict[str, Any]] = []
        self.audit: dict[str, Any] = {}
        self._forward_purpose: str | None = None
        self._native_prefix_length = 0
        self.model = TinyReceiver(self)

    def ids(self, values: Any) -> torch.Tensor:
        return torch.tensor(list(values), dtype=torch.long).reshape(1, -1)

    def render(self, case: dict[str, Any], *, counterfactual: bool) -> dict[str, Any]:
        variant = "counterfactual" if counterfactual else "original"
        return {
            "prefix_ids": [12, 13] if counterfactual else [10, 11],
            "suffix_ids": [20],
            "empty_ids": [30],
            "geometry": {"domain": "target", "variant": variant},
            "case": case,
        }

    def sync(self) -> None:
        return None


def _canonical(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _digest(value: Any) -> str:
    return _canonical(value)


def _geometry(variant: str, domain: str) -> dict[str, Any]:
    prefix = [12, 13] if variant == "counterfactual" and domain == "target" else [10, 11]
    if domain == "source":
        prefix = [42, 43]
    semantic = {"domain": domain, "variant": variant}
    return {
        "prefix_ids": {"count": 2, "sha256": _canonical(prefix)},
        "suffix_ids": {"count": 1, "sha256": _canonical([20])},
        "empty_ids": {"count": 1, "sha256": _canonical([30])},
        "attention_mask": {"count": 2, "sha256": _canonical([1, 1])},
        "token_positions": {"count": 2, "sha256": _canonical([0, 1])},
        "content_shape": [1, 2, 1],
        "semantic_coordinates_sha256": _canonical(semantic),
    }


def _inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    pairs = []
    captures = []
    categories = ("comparison", "lookup", "prose", "relation")
    for category, count in zip(categories, (7, 4, 7, 11), strict=True):
        for index in range(count):
            case_id = f"{category}-{index:02d}"
            case_sha = _canonical({"id": case_id})
            variants = {}
            for variant, answer, answer_id, source_value in (
                ("original", "alpha", 1, 1.0),
                ("counterfactual", "beta", 2, -1.0),
            ):
                source_geometry = _geometry(variant, "source")
                target_geometry = _geometry(variant, "target")
                boundary = {"count": 1, "sha256": _canonical([answer_id])}
                variants[variant] = {
                    "counterfactual": variant == "counterfactual",
                    "answer": answer,
                    "source_geometry": source_geometry,
                    "target_geometry": target_geometry,
                    "answer_boundary": boundary,
                }
                captures.append({
                    "case_id": case_id,
                    "category": category,
                    "variant": variant,
                    "source_geometry": source_geometry,
                    "target_geometry": target_geometry,
                    "answer": answer,
                    "answer_boundary": boundary,
                    "artifact": {
                        "path": f"{case_id}-{variant}.pt",
                        "shape": [1, 2, 1],
                        "dtype": "torch.float32",
                        "test_source_value": source_value,
                        "metadata": {},
                    },
                })
            pairs.append({
                "case_id": case_id,
                "category": category,
                "question": "Which fact?",
                "case_sha256": case_sha,
                "case": {"id": case_id, "question": "Which fact?"},
                "variants": variants,
            })
    broad_ids = [row["case_id"] for row in pairs]
    repetition_ids = [row["case_id"] for row in pairs if int(row["case_id"].rsplit("-", 1)[1]) < 4]
    broad_schedule = broad_ids * 4
    by_category = {category: [case_id for case_id in repetition_ids if case_id.startswith(category + "-")]
                   for category in categories}
    counters = {category: 0 for category in categories}
    pair_by_id = {row["case_id"]: row for row in pairs}
    repetition_schedule = []
    for case_id in broad_schedule:
        category = pair_by_id[case_id]["category"]
        repetition_schedule.append(by_category[category][counters[category] % 4])
        counters[category] += 1
    category_sequence = [pair_by_id[case_id]["category"] for case_id in broad_schedule]
    prepared_body = {
        "schema": "paired-source-coverage-prepared/v1",
        "selection": {
            "broad_case_ids": broad_ids, "repetition_case_ids": repetition_ids,
            "broad_case_ids_sha256": _canonical(broad_ids),
            "repetition_case_ids_sha256": _canonical(repetition_ids),
            "broad_case_count": 29, "repetition_case_count": 16,
            "category_counts": {
                "broad": {"comparison": 7, "lookup": 4, "prose": 7, "relation": 11},
                "repetition": {"comparison": 4, "lookup": 4, "prose": 4, "relation": 4},
            },
        },
        "schedules": {
            "broad": broad_schedule, "repetition": repetition_schedule,
            "broad_sha256": _canonical(broad_schedule),
            "repetition_sha256": _canonical(repetition_schedule),
            "category_sequence_sha256": _canonical(category_sequence),
            "category_counts": {"comparison": 28, "lookup": 16, "prose": 28, "relation": 44},
        },
        "pairs": pairs,
    }
    prepared = {**prepared_body, "prepared_sha256": _canonical(prepared_body)}
    for row in captures:
        variant = row["variant"]
        pair = next(item for item in pairs if item["case_id"] == row["case_id"])
        row["artifact"]["metadata"] = {
            "case_id": row["case_id"],
            "category": row["category"],
            "variant": variant,
            "prepared_sha256": prepared["prepared_sha256"],
            "case_sha256": pair["case_sha256"],
            "question_sha256": _canonical(pair["question"]),
            "source_geometry": row["source_geometry"],
            "target_geometry": row["target_geometry"],
            "semantic_geometry": {
                "source": {"domain": "source", "variant": variant},
                "target": {"domain": "target", "variant": variant},
            },
        }
    manifest = {"captures": captures, "manifest_sha256": "a" * 64}
    return prepared, manifest


def _manifest(module: torch.nn.Module) -> dict[str, Any]:
    rows = []
    for name, tensor in module.state_dict().items():
        rows.append({
            "name": name,
            "canonical_fp32_sha256": hashlib.sha256(
                tensor.detach().cpu().float().numpy().tobytes()
            ).hexdigest(),
        })
    return {"tensors": rows}


class FakeDevice:
    def __init__(self, *, cleanup_bytes: int = 0) -> None:
        self.runtime = FakeRuntime()
        self.memory_calls: list[str] = []
        self.cleanup_bytes = cleanup_bytes

    def build_runtime(self, *_args: Any) -> FakeRuntime:
        return self.runtime

    @contextmanager
    def wrap_adapter_loader(self, *_args: Any):
        yield

    def parameter_manifest(self, _torch: Any, module: torch.nn.Module) -> dict[str, Any]:
        return _manifest(module)

    def record_memory(self, _plan: Any, _output: Any, _stage: Any, event: str,
                      _device: Any, **_fields: Any) -> None:
        self.memory_calls.append(event)

    def cleanup(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        if self.cleanup_bytes:
            raise RuntimeError("cleanup failed")
        return {"allocated_after_cublas_clear": 0, "reserved_after_cleanup": 0}


def _core(manifest: dict[str, Any]) -> dict[str, Any]:
    def validate_capture_manifest(_path: Path, *, prepared: Any) -> dict[str, Any]:
        assert prepared["prepared_sha256"]
        return manifest

    pair_capture = SimpleNamespace(
        canonical_sha256=_canonical,
        validate_capture_manifest=validate_capture_manifest,
    )

    def load_content(_path: str, artifact: dict[str, Any], *, mmap: bool) -> torch.Tensor:
        assert mmap is True
        value = float(artifact["test_source_value"])
        return torch.tensor([[[value], [value / 2]]], dtype=torch.float32)

    def load_adapter(*_args: Any, **_kwargs: Any) -> tuple[Any, dict[str, Any]]:
        return TinyAdapter(), {
            "schema": "mesh-directed-adapter/v2",
            "step": 4608,
            "provenance": {
                "source_identity": STAGE.SOURCE_IDENTITY,
                "target_identity": STAGE.TARGET_IDENTITY,
            },
        }

    def exact_answer_ids(_runtime: Any, _rendered: Any, answer: str) -> list[int]:
        return [1 if answer == "alpha" else 2, 3]

    def online_target_supervision(
        runtime: FakeRuntime, _rendered: Any, suffix: list[int], answer: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runtime._forward_purpose = "training_supervision"
        try:
            with torch.no_grad():
                output = runtime.model(
                    input_ids=runtime.ids(suffix), use_cache=True,
                    logits_to_keep=len(answer),
                )
        finally:
            runtime._forward_purpose = None
        return output.logits.detach(), torch.zeros((1, 2, 1), dtype=torch.float32)

    def checkpoint(adapter: Any, path: Path, *, step: int, provenance: Any) -> None:
        torch.save({
            "schema": "mesh-directed-adapter/v2",
            "state_dict": adapter.state_dict(),
            "step": step,
            "provenance": provenance,
            "quality_certified": False,
        }, path)

    campaign = SimpleNamespace(
        load_adapter=load_adapter,
        exact_answer_ids=exact_answer_ids,
        online_target_supervision=online_target_supervision,
        normalized_cache_mse=lambda predicted, target, _scale: torch.nn.functional.mse_loss(
            predicted, target
        ),
        checkpoint=checkpoint,
        digest=_digest,
    )
    return {
        "mesh_campaign": campaign,
        "mesh_adapter": SimpleNamespace(
            map_content=lambda adapter, source, _plan: adapter.weight * source,
        ),
        "mesh_architectures": SimpleNamespace(
            content_to_cache=lambda content, _model: FakeCache(content),
        ),
        "mesh_rendering": SimpleNamespace(
            alignment_plan=lambda _source, _target, device: FakeAlignment(),
        ),
        "pair_train": TRAIN,
        "pair_capture": pair_capture,
        "runtime_cache": SimpleNamespace(load_content=load_content),
    }


class FakeHandle:
    def remove(self) -> None:
        return None


def _pilot() -> Any:
    def install(_torch: Any, runtime: Any, audit: dict[str, Any]) -> tuple[Any, ...]:
        runtime.audit = audit
        return (FakeHandle(),)

    return SimpleNamespace(_install_forward_audit=install)


def _plan(parent: Path) -> dict[str, Any]:
    checkpoint = {
        "path": str(parent.resolve()),
        "sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "bytes": parent.stat().st_size,
    }
    return {
        "plan_sha256": "b" * 64,
        "bindings": {
            "checkpoint": checkpoint,
            "protocol": {"path": "/bound/protocol.json", "sha256": "c" * 64, "bytes": 10},
        },
    }


def test_run_training_stage_writes_exact_endpoint_and_durable_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "arm"
    output.mkdir()
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"bound-parent-step-4608")
    prepared, manifest = _inputs()
    capture_path = tmp_path / "capture-manifest.json"
    capture_path.write_text("{}")
    device = FakeDevice()
    monkeypatch.setattr(
        STAGE, "_adapter_domain",
        lambda _torch, _adapter: {"dtype": "torch.float32", "device": "cuda:0", "finite": True},
    )
    monkeypatch.setattr(STAGE, "_validate_recipient_runtime", lambda _runtime: None)

    summary = STAGE.run_training_stage(
        output, _plan(parent), _core(manifest), device, _pilot(), prepared,
        capture_path, parent, "broad",
    )

    assert summary["schema"] == "paired-source-coverage-training-stage-result/v1"
    assert summary["arm"] == "broad" and summary["updates"] == 116
    assert summary["training_rows"] == 116 and summary["train_margins"]["directions"] == 58
    assert summary["checkpoint"]["step"] == 116
    assert summary["checkpoint"]["state_manifest"] == summary["adapter"]["state_manifest"]
    assert summary["adapter"]["changed_tensors"] >= 1
    assert summary["final_cleanup"]["allocated_after_cublas_clear"] == 0
    assert len(device.memory_calls) == 116
    assert len((output / "training.jsonl").read_text().splitlines()) == 116
    assert len((output / "train-margins.jsonl").read_text().splitlines()) == 58
    saved = torch.load(output / "endpoint.pt", map_location="cpu", weights_only=True)
    objective = saved["provenance"]["paired_source_coverage"]
    assert objective["arm"] == "broad"
    assert objective["relative_step"] == 116 and objective["optimizer_resumed"] is False
    assert objective["parent_checkpoint_sha256"] == _plan(parent)["bindings"]["checkpoint"]["sha256"]


def test_prepared_hash_and_capture_crosslink_fail_before_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "arm"
    output.mkdir()
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    prepared, manifest = _inputs()
    prepared["pairs"][0]["question"] = "mutated"
    device = FakeDevice()
    monkeypatch.setattr(
        STAGE, "_adapter_domain",
        lambda _torch, _adapter: {"dtype": "torch.float32", "device": "cuda:0", "finite": True},
    )
    monkeypatch.setattr(STAGE, "_validate_recipient_runtime", lambda _runtime: None)
    with pytest.raises(STAGE.TrainingStageError, match="internal hash"):
        STAGE.run_training_stage(
            output, _plan(parent), _core(manifest), device, _pilot(), prepared,
            tmp_path / "manifest.json", parent, "repetition",
        )
    assert not (output / "endpoint.pt").exists()


def test_repetition_margin_rows_label_13_untrained_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "repetition"
    output.mkdir()
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent-step-4608")
    prepared, manifest = _inputs()
    monkeypatch.setattr(
        STAGE, "_adapter_domain",
        lambda _torch, _adapter: {"dtype": "torch.float32", "device": "cuda:0", "finite": True},
    )
    monkeypatch.setattr(STAGE, "_validate_recipient_runtime", lambda _runtime: None)
    summary = STAGE.run_training_stage(
        output, _plan(parent), _core(manifest), FakeDevice(), _pilot(), prepared,
        tmp_path / "manifest.json", parent, "repetition",
    )
    rows = [json.loads(line) for line in (output / "train-margins.jsonl").read_text().splitlines()]
    untrained = {row["case_id"] for row in rows if row["trained_in_arm"] is False}
    assert len(untrained) == 13
    assert sum(row["trained_in_arm"] is False for row in rows) == 26
    assert all(row["original_subset"] is (row["case_id"] not in untrained) for row in rows)
    assert summary["train_margins"]["untrained_case_count"] == 13
    assert summary["train_margins"]["original_subset_directions"] == 32
    assert summary["train_margins"]["new_subset_directions"] == 26
    assert summary["train_fit_validity"]["new_subset_positive_23_of_26"] is None


def test_final_cleanup_failure_prevents_summary_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "arm"
    output.mkdir()
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    prepared, manifest = _inputs()
    monkeypatch.setattr(
        STAGE, "_adapter_domain",
        lambda _torch, _adapter: {"dtype": "torch.float32", "device": "cuda:0", "finite": True},
    )
    monkeypatch.setattr(STAGE, "_validate_recipient_runtime", lambda _runtime: None)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        STAGE.run_training_stage(
            output, _plan(parent), _core(manifest), FakeDevice(cleanup_bytes=1),
            _pilot(), prepared, tmp_path / "manifest.json", parent, "repetition",
        )
    assert not (output / "training-summary.json").exists()


def test_endpoint_state_must_equal_trained_adapter_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "arm"
    output.mkdir()
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    prepared, manifest = _inputs()
    core = _core(manifest)
    original_checkpoint = core["mesh_campaign"].checkpoint

    def corrupted_checkpoint(adapter: Any, path: Path, *, step: int, provenance: Any) -> None:
        original_checkpoint(adapter, path, step=step, provenance=provenance)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        first = next(iter(saved["state_dict"]))
        saved["state_dict"][first] = saved["state_dict"][first] + 1
        torch.save(saved, path)

    core["mesh_campaign"].checkpoint = corrupted_checkpoint
    monkeypatch.setattr(
        STAGE, "_adapter_domain",
        lambda _torch, _adapter: {"dtype": "torch.float32", "device": "cuda:0", "finite": True},
    )
    monkeypatch.setattr(STAGE, "_validate_recipient_runtime", lambda _runtime: None)
    with pytest.raises(STAGE.TrainingStageError, match="differs from trained adapter"):
        STAGE.run_training_stage(
            output, _plan(parent), core, FakeDevice(), _pilot(), prepared,
            tmp_path / "manifest.json", parent, "repetition",
        )
    assert (output / "endpoint.pt").is_file()
    assert not (output / "training-summary.json").exists()


def test_adapter_domain_rejects_non_cuda_or_nonfinite_state() -> None:
    adapter = TinyAdapter()
    with pytest.raises(STAGE.TrainingStageError, match="finite FP32 on cuda:0"):
        STAGE._adapter_domain(torch, adapter)
    with torch.no_grad():
        adapter.weight.fill_(float("nan"))
    with pytest.raises(STAGE.TrainingStageError, match="finite FP32 on cuda:0"):
        STAGE._adapter_domain(torch, adapter)
