from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import pilot_runtime_v2 as pilot_runtime


def _capture(root: Path) -> Path:
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "arguments": {"mode": "capture", "model": "qwen3", "dtype": "float16"},
                "models": {"qwen3": {"identity": pilot_runtime.SOURCE_IDENTITY}},
            }
        )
    )
    (root / "DONE.json").write_text(json.dumps({"finished": 1}))
    return root


def _args(tmp_path: Path) -> argparse.Namespace:
    checkpoint = tmp_path / "step-04608.pt"
    checkpoint.write_bytes(b"checkpoint")
    cases = tmp_path / "cases.json"
    cases.write_text("[]")
    return argparse.Namespace(
        device="cuda:0",
        dtype="float32",
        attention="eager",
        source="qwen3",
        target="phi3",
        target_supervision="online",
        adapter_kind="position",
        rank=256,
        residual_rank=64,
        mixer_only_steps=0,
        max_new_tokens=8,
        steps=64,
        eval_every=64,
        queries_per_prefix=8,
        mse_weight=0.02,
        kl_weight=1.0,
        lr=3e-5,
        seed=20260926,
        alignment_backend="reference",
        switch_target_supervision=False,
        upgrade_v1=False,
        upgrade_v2=False,
        checkpoint=checkpoint,
        source_capture=_capture(tmp_path / "source"),
        dev_source_capture=_capture(tmp_path / "dev-source"),
        cases=cases,
    )


def _plan(tmp_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    categories = ("comparison", "lookup", "prose", "relation")
    return {
        "bindings": {
            "checkpoint": {
                "path": str(args.checkpoint),
                "sha256": pilot_runtime._file_sha256(args.checkpoint),
            },
            "schedule_helper": {
                "path": str(Path(pilot_runtime.__file__).with_name("schedule_contract.py")),
                "sha256": pilot_runtime._file_sha256(
                    Path(pilot_runtime.__file__).with_name("schedule_contract.py")
                ),
                "bytes": Path(pilot_runtime.__file__).with_name("schedule_contract.py").stat().st_size,
            },
        },
        "pilot": {
            "updates": 64,
            "mse_weight": 0.02,
            "queries_per_prefix": 8,
            "training_case_count": 1536,
            "development_case_ids": [
                *[f"{category}-0" for category in categories],
                *[f"natural-{index}" for index in range(4)],
            ],
            "development_subset": {"exact_per_category": 1, "natural": 4},
            "quality_certified": False,
            "promotion_allowed": False,
        },
    }


def test_pilot_arguments_bind_fresh_warm_start_and_qwen_fp16_captures(
    tmp_path: Path,
) -> None:
    args = _args(tmp_path)
    plan = _plan(tmp_path, args)
    result = pilot_runtime.validate_pilot_arguments(plan, args)
    assert result["arguments"]["steps"] == 64
    assert result["source_captures"]["train"]["execution_dtype"] == "float16"
    assert result["development_case_ids"] == plan["pilot"]["development_case_ids"]

    changed = copy.copy(args)
    changed.mse_weight = 0.002
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="mse_weight"):
        pilot_runtime.validate_pilot_arguments(plan, changed)
    changed = copy.copy(args)
    changed.switch_target_supervision = True
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="migration"):
        pilot_runtime.validate_pilot_arguments(plan, changed)
    capture_config = Path(args.source_capture) / "config.json"
    value = json.loads(capture_config.read_text())
    value["arguments"]["dtype"] = "bfloat16"
    capture_config.write_text(json.dumps(value))
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="Qwen FP16"):
        pilot_runtime.validate_pilot_arguments(plan, args)


class TinyCache:
    def __init__(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ((key, value),)

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return self.pairs


class TinyReceiver(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4), requires_grad=False)

    def forward(
        self, input_ids: torch.Tensor, past_key_values: TinyCache | None = None
    ) -> SimpleNamespace:
        value = self.weight.sum()
        if past_key_values is not None:
            value = value + past_key_values.pairs[0][0].mean()
        logits = value.expand(input_ids.shape[0], input_ids.shape[1], 4)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def _audit() -> dict[str, Any]:
    return {
        "forward_calls": 0,
        "cached_gradient_calls": 0,
        "cache_connected_tensors": 0,
        "cache_total_tensors": 0,
        "cached_evaluation_calls": 0,
        "uncached_calls": 0,
        "teacher_training_calls": 0,
        "mapped_training_calls": 0,
        "mapped_evaluation_calls": 0,
        "native_evaluation_calls": 0,
        "maximum_cache_tokens": 0,
        "samples": [],
    }


def test_forward_audit_proves_every_kv_tensor_connected_and_frozen_target() -> None:
    model = TinyReceiver()
    runtime = SimpleNamespace(model=model, _forward_purpose=None)
    audit = _audit()
    handles = pilot_runtime._install_forward_audit(
        torch, runtime, audit, device_type="cpu"
    )
    pairs = tuple(
        (torch.ones(1, 1, 3, 2, requires_grad=True),
         torch.ones(1, 1, 3, 2, requires_grad=True))
        for _ in range(3)
    )
    cache = TinyCache(pairs[0][0], pairs[0][1])
    cache.pairs = pairs
    output = model(input_ids=torch.tensor([[1, 2]]), past_key_values=cache)
    output.logits.sum().backward()
    for handle in handles:
        handle.remove()
    assert pairs[0][0].grad is not None and float(pairs[0][0].grad.abs().sum()) > 0
    assert audit["forward_calls"] == audit["mapped_training_calls"] == 1
    assert audit["cached_gradient_calls"] == 1
    assert audit["cache_connected_tensors"] == audit["cache_total_tensors"] == 6
    sample = audit["samples"][0]
    assert sample["cache_connected_tensors"] == sample["cache_total_tensors"] == 6
    assert sample["cache_gradient_connectivity"] == [
        {"layer": layer, "key_requires_grad": True, "value_requires_grad": True}
        for layer in range(3)
    ]
    assert all(parameter.grad is None for parameter in model.parameters())

    detached = TinyCache(pairs[0][0].detach(), pairs[0][1].detach())
    handles = pilot_runtime._install_forward_audit(
        torch, runtime, _audit(), device_type="cpu"
    )
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="detached"):
        model(input_ids=torch.tensor([[1]]), past_key_values=detached)
    for handle in handles:
        handle.remove()


@pytest.mark.parametrize("layer", [0, 1, 2])
@pytest.mark.parametrize("component", [0, 1], ids=["key", "value"])
def test_forward_audit_rejects_any_detached_layer_component(
    layer: int, component: int
) -> None:
    model = TinyReceiver()
    runtime = SimpleNamespace(model=model, _forward_purpose=None)
    pairs = [
        [torch.ones(1, 1, 2, 2, requires_grad=True),
         torch.ones(1, 1, 2, 2, requires_grad=True)]
        for _ in range(3)
    ]
    pairs[layer][component] = pairs[layer][component].detach()
    cache = TinyCache(pairs[0][0], pairs[0][1])
    cache.pairs = tuple((item[0], item[1]) for item in pairs)
    handles = pilot_runtime._install_forward_audit(
        torch, runtime, _audit(), device_type="cpu"
    )
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="detached K/V"):
        model(input_ids=torch.tensor([[1]]), past_key_values=cache)
    for handle in handles:
        handle.remove()


def test_old_any_connected_blind_spot_is_rejected() -> None:
    model = TinyReceiver()
    runtime = SimpleNamespace(model=model, _forward_purpose=None)
    connected_key = torch.ones(1, 1, 2, 2, requires_grad=True)
    detached_value = torch.ones_like(connected_key).detach()
    cache = TinyCache(connected_key, detached_value)
    assert any(tensor.requires_grad for pair in cache.pairs for tensor in pair)
    handles = pilot_runtime._install_forward_audit(
        torch, runtime, _audit(), device_type="cpu"
    )
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="detached K/V"):
        model(input_ids=torch.tensor([[1]]), past_key_values=cache)
    for handle in handles:
        handle.remove()


def test_tiny_adapter_cache_receiver_backward_remains_connected() -> None:
    class Adapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self) -> TinyCache:
            pairs = tuple(
                (self.weight.expand(1, 1, 2, 2) * (layer + 1),
                 self.weight.expand(1, 1, 2, 2) * (layer + 2))
                for layer in range(3)
            )
            result = TinyCache(pairs[0][0], pairs[0][1])
            result.pairs = pairs
            return result

    model = TinyReceiver()
    runtime = SimpleNamespace(model=model, _forward_purpose=None)
    audit = _audit()
    handles = pilot_runtime._install_forward_audit(
        torch, runtime, audit, device_type="cpu"
    )
    adapter = Adapter()
    output = model(input_ids=torch.tensor([[1, 2]]), past_key_values=adapter())
    output.logits.sum().backward()
    for handle in handles:
        handle.remove()
    assert adapter.weight.grad is not None and float(adapter.weight.grad) > 0
    assert audit["cache_connected_tensors"] == audit["cache_total_tensors"] == 6
    assert all(parameter.grad is None for parameter in model.parameters())


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.5], dtype=torch.float16))


class FakeLoader:
    calls: list[dict[str, Any]] = []

    @classmethod
    def from_pretrained(cls, _path: Any, **kwargs: Any) -> FakeModel:
        cls.calls.append(dict(kwargs))
        return FakeModel()


class FakeAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))


class FakeCampaign:
    AutoModelForCausalLM: Any = FakeLoader

    @staticmethod
    def emit(_event: str, **_values: Any) -> None:
        return None

    @staticmethod
    def ModelRuntime(
        _manifest: Any, _alias: str, _device: str, dtype: str, attention: str
    ) -> Any:
        model = FakeCampaign.AutoModelForCausalLM.from_pretrained(
            "phi", dtype=getattr(torch, dtype), attn_implementation=attention,
            use_safetensors=True,
        )
        return SimpleNamespace(
            model=model,
            identity=pilot_runtime.TARGET_IDENTITY,
            device=torch.device("cpu"),
        )

    @staticmethod
    def load_adapter(*_args: Any, **_kwargs: Any) -> tuple[FakeAdapter, dict[str, Any]]:
        return FakeAdapter(), {
            "schema": "mesh-directed-adapter/v2",
            "step": 4608,
            "quality_certified": False,
        }

    @staticmethod
    def training_queries(case: dict[str, Any], visit: int, count: int) -> list[dict[str, Any]]:
        return [{**case, "training_query_key": f"key-{visit}"} for _ in range(count)]

    @staticmethod
    def evaluate_adapter(
        _runtime: Any, _source: Any, _adapter: Any, cases: list[dict[str, Any]],
        _output: Path, **_kwargs: Any,
    ) -> dict[str, Any]:
        return {"case_count": len(cases)}

    @staticmethod
    def digest(value: Any) -> str:
        return pilot_runtime._canonical_sha256(value)


class FakeDevice:
    memory: list[str] = []

    @staticmethod
    def parameter_manifest(_torch: Any, module: Any) -> dict[str, Any]:
        return {
            "tensor_count": len(module.state_dict()),
            "values": [float(value) for tensor in module.state_dict().values() for value in tensor.float().flatten()]
        }

    @classmethod
    def record_memory(
        cls, _plan: Any, _output: Any, _stage: str, event: str, _device: Any,
        **_fields: Any,
    ) -> None:
        cls.memory.append(event)


def test_training_hooks_restore_globals_bind_schedule_and_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = (
        FakeCampaign.AutoModelForCausalLM,
        FakeCampaign.ModelRuntime,
        FakeCampaign.load_adapter,
        FakeCampaign.training_queries,
        FakeCampaign.evaluate_adapter,
        FakeCampaign.emit,
    )
    monkeypatch.setattr(pilot_runtime, "_require_module_domain", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pilot_runtime, "_install_forward_audit", lambda *_args, **_kwargs: ())
    plan = {
        "pilot": {
            "development_case_ids": [
                "comparison-0", "lookup-0", "prose-0", "relation-0",
                "natural-0", "natural-1", "natural-2", "natural-3",
            ]
        }
    }
    audit = {
        **_audit(),
        "observed_schedule": [],
        "development_evaluations": 0,
        "update_memory_events": 0,
    }
    dev_cases = [
        {"id": f"{category}-0", "category": category, "question": category, "answer": "a"}
        for category in ("comparison", "lookup", "prose", "relation")
    ] + [
        {"id": f"natural-{index}", "category": "natural", "continuation": "text"}
        for index in range(4)
    ]
    with pilot_runtime._training_hooks(plan, FakeCampaign, FakeDevice, tmp_path, audit):
        runtime = FakeCampaign.ModelRuntime({}, "phi3", "cpu", "float32", "eager")
        _adapter, _saved = FakeCampaign.load_adapter("checkpoint")
        views = FakeCampaign.training_queries(
            {"id": "lookup", "category": "lookup", "question": "q", "answer": "a"},
            1,
            2,
        )
        summary = FakeCampaign.evaluate_adapter(
            runtime, None, object(), dev_cases, tmp_path / "dev.jsonl"
        )
        FakeCampaign.emit("train", step=1, loss=1.0, grad_norm=0.5)
        assert len(views) == 2
        assert summary["pilot_subset_only"] is True
    assert (
        FakeCampaign.AutoModelForCausalLM,
        FakeCampaign.ModelRuntime,
        FakeCampaign.load_adapter,
        FakeCampaign.training_queries,
        FakeCampaign.evaluate_adapter,
        FakeCampaign.emit,
    ) == original
    assert FakeLoader.calls[-1]["dtype"] == torch.float16
    assert FakeLoader.calls[-1]["local_files_only"] is True
    assert [
        view["continuation_sha256"]
        for view in audit["observed_schedule"][0]["views"]
    ] == [pilot_runtime._canonical_sha256(None)] * 2
    assert audit["development_evaluations"] == 1
    assert FakeDevice.memory == [
        "model_loaded",
        "parent_adapter_loaded",
        "update_00001",
        "training_complete",
    ]


def test_training_rows_require_finite_positive_gradients_and_source_only_traces(
    tmp_path: Path,
) -> None:
    schedule = []
    rows = []
    for index in range(1, 65):
        schedule.append(
            {
                "case_id": f"case-{index}",
                "category": "lookup",
                "actual_query_count": 1,
                "query_keys": [None],
            }
        )
        rows.append(
            {
                "step": index,
                "case_id": f"case-{index}",
                "task": "lookup",
                "query_count": 1,
                "training_query_keys": [None],
                "loss": 1.0,
                "ce": 0.8,
                "kl": 0.1,
                "mse": 0.2,
                "grad_norm": 0.3,
                "step_seconds": 0.5,
                "query_metrics": [
                    {
                        "mapped_forward_trace": {
                            "cache_present": True,
                            "prefix_tokens_forwarded": 0,
                            "used_native_prefix": False,
                            "generated_native_prefix": False,
                        }
                    }
                ],
            }
        )
    path = tmp_path / "training.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert pilot_runtime._validate_training_rows(path, schedule)["rows"] == 64
    rows[-1]["task"] = "relation"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="schedule"):
        pilot_runtime._validate_training_rows(path, schedule)
    rows[-1]["task"] = "lookup"
    rows[-1]["grad_norm"] = 0.0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="nonpositive"):
        pilot_runtime._validate_training_rows(path, schedule)


def test_checkpoint_roundtrip_binds_parent_schedule_and_changed_endpoint(
    tmp_path: Path,
) -> None:
    parent_sha = "a" * 64

    class CheckpointCampaign:
        @staticmethod
        def load_adapter(
            path: Path,
            _device: str,
            *,
            source_identity: str,
            target_identity: str,
        ) -> tuple[FakeAdapter, dict[str, Any]]:
            assert source_identity == pilot_runtime.SOURCE_IDENTITY
            assert target_identity == pilot_runtime.TARGET_IDENTITY
            adapter = FakeAdapter()
            adapter.weight.data.fill_(2.0 if "00064" in path.name else 1.0)
            return adapter, {
                "schema": "mesh-directed-adapter/v2",
                "step": 64 if "00064" in path.name else 0,
                "quality_certified": False,
                "provenance": {
                    "source_identity": pilot_runtime.SOURCE_IDENTITY,
                    "target_identity": pilot_runtime.TARGET_IDENTITY,
                    "parent_checkpoint_sha256": parent_sha,
                    "training_schedule": {
                        "query_objective": pilot_runtime.EXPECTED_QUERY_OBJECTIVE
                    },
                    "target_supervision": {
                        "mode": "online",
                        "dtype": "float32",
                        "attention": "eager",
                        "quantization": "model_dtype_then_float32",
                    },
                },
            }

    initial_path = tmp_path / "initial.pt"
    endpoint_path = tmp_path / "step-00064.pt"
    initial_path.write_bytes(b"initial")
    endpoint_path.write_bytes(b"endpoint")
    initial = pilot_runtime._validate_checkpoint(
        CheckpointCampaign,
        initial_path,
        FakeDevice,
        expected_step=0,
        parent_sha256=parent_sha,
    )
    endpoint = pilot_runtime._validate_checkpoint(
        CheckpointCampaign,
        endpoint_path,
        FakeDevice,
        expected_step=64,
        parent_sha256=parent_sha,
    )
    assert initial["state_manifest"] != endpoint["state_manifest"]
    assert endpoint["query_objective"] == pilot_runtime.EXPECTED_QUERY_OBJECTIVE


def test_smoke_evaluation_binds_exact_eight_ids_without_rewriting_rows(
    tmp_path: Path,
) -> None:
    case_ids = [f"case-{index}" for index in range(8)]
    for step in (0, 64):
        rows_path = tmp_path / f"dev-step-{step:05d}.jsonl"
        rows_path.write_text(
            "".join(json.dumps({"case_id": case_id, "answer": "x"}) + "\n" for case_id in case_ids)
        )
        (tmp_path / f"dev-step-{step:05d}-summary.json").write_text(
            json.dumps({"cases": 8})
        )
        before = rows_path.read_bytes()
        record = pilot_runtime._validate_smoke_evaluation(
            tmp_path, step=step, expected_case_ids=case_ids
        )
        assert record["rows"]["count"] == 8
        assert record["subset_only"] is True
        assert record["development_screen"] is False
        assert record["qualification_allowed"] is False
        assert rows_path.read_bytes() == before

    changed = list(case_ids)
    changed[-1] = changed[0]
    with pytest.raises(pilot_runtime.PilotRuntimeError, match="inventory"):
        pilot_runtime._validate_smoke_evaluation(
            tmp_path, step=0, expected_case_ids=changed
        )


def test_observed_schedule_matches_real_frozen_218_objective_contract(
    tmp_path: Path,
) -> None:
    here = Path(pilot_runtime.__file__).resolve().parent
    root = here.parent
    helper_path = here / "schedule_contract.py"
    spec = importlib.util.spec_from_file_location("pilot_schedule_fixture", helper_path)
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    cases_path = root / "mps-capture-qwen3-train-scale-v1/cases.json"
    dev_path = root / "mps-capture-qwen3-dev-scale-v1/cases.json"
    contract = helper.build_contract(cases_path, dev_path)
    contract_path = tmp_path / "schedule.json"
    contract_path.write_text(json.dumps(contract) + "\n")
    args = _args(tmp_path)
    plan = _plan(tmp_path, args)
    plan["pilot"]["development_case_ids"] = [
        record["case_id"] for record in contract["evaluation_inventory"]
    ]
    plan["schedule_contract"] = {
        "path": str(contract_path),
        "sha256": pilot_runtime._file_sha256(contract_path),
        "bytes": contract_path.stat().st_size,
    }
    loaded, validator = pilot_runtime._load_schedule_contract(plan)
    indexed = {case["id"]: case for case in json.loads(cases_path.read_text())}
    observed = []
    for expected in contract["schedule"]:
        case = indexed[expected["case_id"]]
        views = helper._training_queries(case, expected["visit"], 8)
        observed.append(
            pilot_runtime._observed_query_record(
                FakeCampaign,
                case,
                expected["visit"],
                8,
                views,
                step=expected["step"],
            )
        )
    validator.validate_observed(loaded, observed)
    assert sum(row["actual_query_count"] for row in observed) == 218
    assert pilot_runtime._canonical_sha256(observed) == contract["schedule_sha256"]
