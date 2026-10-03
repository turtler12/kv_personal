from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


execution = load("routing_execution_tested", HERE / "routing_execution.py")


def _load_actual_campaign(monkeypatch: pytest.MonkeyPatch) -> Any:
    base = HERE.parent / "mps-qwen-phi-train-multiquery-v1-memory4"
    loaded = None
    for name in (
        "mesh_manifest", "mesh_data", "mesh_rendering", "mesh_adapter",
        "mesh_architectures", "mesh_mixer", "mesh_campaign",
    ):
        path = base / f"execution-{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, loaded)
        spec.loader.exec_module(loaded)
    assert loaded is not None
    return loaded


class Cache:
    def __init__(self, values: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.values = values

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return tuple(self.values)

    def get_seq_length(self) -> int:
        return int(self.values[0][0].shape[-2])


def test_cache_exact_checks_both_k_and_v() -> None:
    rows = [(torch.arange(6).reshape(1, 1, 3, 2), torch.ones(1, 1, 3, 2))]
    assert execution._cache_exact(torch, Cache(rows), Cache([
        (rows[0][0].clone(), rows[0][1].clone())
    ]))
    changed = rows[0][1].clone()
    changed[..., 1, :] = 0
    assert not execution._cache_exact(torch, Cache(rows), Cache([
        (rows[0][0].clone(), changed)
    ]))


def test_instrumented_runtime_rejects_wrong_suffix_and_records_sourcezero() -> None:
    calls = []

    def forward(ids: Any, cache: Any, keep: int, purpose: str) -> Any:
        calls.append((ids.clone(), keep, purpose))
        return SimpleNamespace(logits=torch.zeros(1, keep, 5))

    base = SimpleNamespace(
        ids=lambda values: torch.tensor([values]),
        teacher=object(),
        map_source=object(),
        prefix_mse=object(),
        forward_cached_training=forward,
        source_fingerprint=None,
    )
    pair_train = SimpleNamespace(
        PairRuntime=lambda *values: SimpleNamespace(
            ids=values[0],
            teacher=values[1],
            map_source=values[2],
            prefix_mse=values[3],
            forward_cached_training=values[4],
            source_fingerprint=values[5],
        )
    )
    campaign = SimpleNamespace(digest=lambda value: f"hash:{value}")
    journal: list[dict[str, Any]] = []
    runtime = execution._instrument_runtime(
        pair_train,
        base,
        campaign,
        journal,
        {("case-a", "original"): (7, 8)},
        {("case-a", "original"): 4},
        {1: "case-a"},
        {
            "diagnostic:parent:case-a:original:sourcezero",
            "step-00001:original:own",
        },
    )
    cache = Cache([(torch.zeros(1, 1, 4, 2), torch.zeros(1, 1, 4, 2))])
    runtime.forward_cached_training(
        torch.tensor([[7, 8]]), cache, 2,
        "diagnostic:parent:case-a:original:sourcezero",
    )
    assert journal == [{
        "execution_id": "diagnostic:parent:case-a:original:sourcezero",
        "purpose": "diagnostic:parent:case-a:original:sourcezero",
        "input_tokens": 2,
        "input_ids_sha256": "hash:[[7, 8]]",
        "input_ids": [7, 8],
        "case_id": "case-a",
        "variant": "original",
        "cache_length": 4,
        "cache_present": True,
        "sourcezero_before_adapter": True,
    }]
    with pytest.raises(execution.RoutingExecutionError, match="suffix IDs"):
        runtime.forward_cached_training(
            torch.tensor([[7, 9]]), cache, 2, "step-00001:original:own"
        )
    assert len(calls) == 1


def test_forward_inventory_is_exact_and_connected() -> None:
    audit = {
        "forward_calls": 2832,
        "teacher_training_calls": 640,
        "mapped_training_calls": 1024,
        "mapped_evaluation_calls": 1168,
        "native_evaluation_calls": 0,
        "cached_gradient_calls": 1024,
        "cached_evaluation_calls": 1168,
        "uncached_calls": 640,
        "cache_connected_tensors": 65536,
        "cache_total_tensors": 65536,
        "maximum_cache_tokens": 9,
    }
    journal = [
        {
            "cache_present": True,
            "input_tokens": 1,
            "input_ids": [index],
            "cache_length": 2,
            "sourcezero_before_adapter": index < 384,
        }
        for index in range(2192)
    ]
    expected = [f"purpose:{index}" for index in range(2192)]
    for row, purpose in zip(journal, expected, strict=True):
        row["purpose"] = purpose
    result = execution._audit_summary(audit, journal, 9, expected)
    assert result["mapped_hook_rows"] == 2192
    assert result["sourcezero_rows"] == 384
    for field, replacement in (
        ("forward_calls", 2831),
        ("cache_connected_tensors", 65535),
    ):
        changed = dict(audit)
        changed[field] = replacement
        with pytest.raises(execution.RoutingExecutionError):
            execution._audit_summary(changed, journal, 9, expected)
    with pytest.raises(execution.RoutingExecutionError, match="maximum"):
        execution._audit_summary(audit, journal, 8, expected)
    changed_order = list(expected)
    changed_order[0], changed_order[1] = changed_order[1], changed_order[0]
    with pytest.raises(execution.RoutingExecutionError, match="hook inventory"):
        execution._audit_summary(audit, journal, 9, changed_order)


def test_expected_purpose_inventory_is_ordered_and_complete() -> None:
    categories = ("comparison", "lookup", "prose", "relation")
    pairs = [
        {"case_id": f"case-{index}", "split": "optimization", "category": category}
        for index, category in enumerate(categories)
    ]
    directions = [
        {"case_id": f"all-{index:02d}", "variant": variant}
        for index in range(64)
        for variant in ("original", "counterfactual")
    ]
    prepared = {
        "pairs": pairs,
        "directions": directions,
    }
    values = execution._expected_purposes(prepared)
    assert len(values) == 2192
    assert values.count("step-00001:original:own") == 2
    assert values[:2] == [
        "initial:fixed:case-0:original:own",
        "initial:fixed:case-0:counterfactual:own",
    ]
    assert values[8:12] == [
        "step-00001:original:own",
        "step-00001:original:crossed",
        "step-00001:counterfactual:own",
        "step-00001:counterfactual:crossed",
    ]
    assert values[-3:] == [
        "diagnostic:routed:all-63:counterfactual:own",
        "diagnostic:routed:all-63:counterfactual:crossed",
        "diagnostic:routed:all-63:counterfactual:sourcezero",
    ]


def test_cleanup_attempts_every_resource_and_preserves_all_errors() -> None:
    calls = []

    class Handle:
        def __init__(self, name: str, fail: bool) -> None:
            self.name, self.fail = name, fail

        def remove(self) -> None:
            calls.append(self.name)
            if self.fail:
                raise RuntimeError(self.name)

    class Stream:
        def close(self) -> None:
            calls.append("stream")
            raise OSError("close")

    errors = execution._cleanup_resources(
        [Handle("first", True), Handle("second", False)], Stream()
    )
    assert calls == ["first", "second", "stream"]
    assert len(errors) == 2
    assert "first" in errors[0]
    assert "close" in errors[1]


def test_parent_boundary_loads_actual_step116_without_step4608_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = _load_actual_campaign(monkeypatch)
    recipient = load("routing_recipient_actual_parent", HERE / "routing_recipient.py")
    cuda_device = load(
        "cuda_device_actual_parent",
        HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1/cuda_device.py",
    )
    parent = HERE.parent / "paired-source-coverage-v1/broad-endpoint-v1.pt"
    binding = {
        "path": str(parent.resolve()),
        "sha256": recipient.PARENT_SHA256,
        "bytes": parent.stat().st_size,
    }
    observed: dict[str, Any] = {}

    def load_actual(*args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        loaded_adapter, saved = campaign.load_adapter(*args, **kwargs)
        observed["saved"] = saved
        return loaded_adapter, saved

    actual_campaign = SimpleNamespace(load_adapter=load_actual)
    adapter, manifest = execution._load_parent_checkpoint(
        torch,
        parent.resolve(),
        binding,
        modules={"routing_recipient": recipient, "mesh_campaign": actual_campaign},
        active_device=torch.device("cpu"),
        parameter_manifest=lambda value: {
            "tensor_count": len([
                tensor for tensor in value.state_dict().values()
                if tensor.is_floating_point()
            ])
        },
    )
    assert type(adapter).__name__ == "PositionAwareAdapter"
    assert manifest == {"tensor_count": 13}
    assert all(
        tensor.dtype == torch.float32 and tensor.device.type == "cpu"
        for tensor in adapter.state_dict().values()
        if tensor.is_floating_point()
    )
    assert 'saved.get("step") != 4608' in inspect.getsource(
        cuda_device.wrap_adapter_loader
    )
    changed = dict(observed["saved"])
    changed["step"] = 4608
    wrong_step_campaign = SimpleNamespace(
        load_adapter=lambda *_args, **_kwargs: (adapter, changed)
    )
    with pytest.raises(recipient.RoutingRecipientError, match="logical checkpoint"):
        recipient.load_fresh_parent(
            torch,
            parent.resolve(),
            binding,
            campaign=wrong_step_campaign,
            device=torch.device("cpu"),
            parameter_manifest=lambda _value: {},
        )


class PairVariant:
    def __init__(
        self,
        name: str,
        source: Any,
        alignment: Any,
        source_tokens: int,
        prefix_ids: tuple[int, ...],
        suffix_ids: tuple[int, ...],
        gold_ids: tuple[int, ...],
        eos_id: int,
        metadata: dict[str, Any],
    ) -> None:
        self.name = name
        self.source = source
        self.alignment = alignment
        self.source_tokens = source_tokens
        self.prefix_ids = prefix_ids
        self.suffix_ids = suffix_ids
        self.gold_ids = gold_ids
        self.eos_id = eos_id
        self.metadata = metadata


def _geometry(prefix: list[int], semantic: dict[str, Any], width: int) -> dict[str, Any]:
    return {
        "prefix_ids": {"count": len(prefix), "sha256": f"h:{prefix}"},
        "suffix_ids": {"count": 1, "sha256": "unused"},
        "empty_ids": {"count": 1, "sha256": "unused"},
        "attention_mask": {"count": len(prefix), "sha256": "unused"},
        "token_positions": {"count": len(prefix), "sha256": "unused"},
        "semantic_coordinates_sha256": f"canon:{semantic}",
        "content_shape": [1, len(prefix), width],
    }


def test_pair_factory_uses_bound_render_alignment_and_gold() -> None:
    target_semantic = {"target": 1}
    source_semantic = {"source": 1}
    target = _geometry([1, 2], target_semantic, 6)
    source_geometry = _geometry([3, 4], source_semantic, 4)
    variants = {}
    captures = {}
    sources = {}
    for index, name in enumerate(("original", "counterfactual")):
        variants[name] = {
            "source_geometry": source_geometry,
            "target_geometry": target,
            "answer": f"a{index}",
            "answer_boundary": {"count": 1, "sha256": f"canon:[{20 + index}]"},
        }
        artifact = {
            "metadata": {
                "prepared_sha256": "prepared",
                "case_sha256": "case-hash",
                "semantic_geometry": {
                    "source": source_semantic,
                    "target": target_semantic,
                },
            }
        }
        captures[("case", name)] = {
            "source_geometry": source_geometry,
            "target_geometry": target,
            "artifact": artifact,
        }
        sources[name] = torch.zeros(1, 2, 4)
    pair_row = {
        "case_id": "case",
        "case_sha256": "case-hash",
        "case": {"id": "case"},
        "question": "q",
        "split": "optimization",
        "category": "lookup",
        "variants": variants,
    }

    def render(_case: Any, *, counterfactual: bool) -> dict[str, Any]:
        index = int(counterfactual)
        return {
            "prefix_ids": [1 + index, 2 + index],
            "suffix_ids": [9],
            "empty_ids": [0],
            "geometry": target_semantic,
        }

    pair_train = SimpleNamespace(
        PairVariant=PairVariant,
        PairedCase=lambda case_id, category, question, original, counterfactual:
        SimpleNamespace(
            case_id=case_id, category=category, question=question,
            original=original, counterfactual=counterfactual,
        ),
        _validate_variant=lambda *_args: None,
    )
    pair_capture = SimpleNamespace(canonical_sha256=lambda value: f"canon:{value}")
    modules = {
        "routing_capture": pair_capture,
        "pair_train": pair_train,
        "mesh_rendering": SimpleNamespace(
            alignment_plan=lambda source, target, *, device:
            (source, target, device)
        ),
        "mesh_campaign": SimpleNamespace(
            exact_answer_ids=lambda _runtime, _rendered, answer:
            [20 + int(answer[-1]), 99]
        ),
        "coverage_stage": SimpleNamespace(_validate_target_render=lambda *_a, **_k: None),
        "capture_rows": captures,
        "prepared_sha256": "prepared",
    }
    runtime = SimpleNamespace(render=render, primary_eos_id=99)
    pair = execution._pair_factory(
        torch, pair_row, sources, runtime=runtime, modules=modules
    )
    assert pair.case_id == "case"
    assert pair.original.gold_ids == (20, 99)
    assert pair.counterfactual.gold_ids == (21, 99)
    assert pair.original.alignment == (source_semantic, target_semantic, "cpu")
    assert pair.original.metadata["split"] == "optimization"


def test_pair_factory_rejects_capture_semantic_drift() -> None:
    # The exact pair construction regression above is the valid fixture; this
    # mutation proves it fails before any recipient forward.
    source = torch.zeros(1, 1, 1)
    row = {
        "case_id": "x", "case_sha256": "c", "case": {}, "question": "q",
        "split": "optimization", "category": "lookup",
        "variants": {
            name: {
                "source_geometry": {
                    "content_shape": [1, 1, 1],
                    "prefix_ids": {"count": 1},
                    "semantic_coordinates_sha256": "expected",
                },
                "target_geometry": {"semantic_coordinates_sha256": "target"},
                "answer": "a", "answer_boundary": {"count": 1, "sha256": "x"},
            }
            for name in ("original", "counterfactual")
        },
    }
    capture = {
        "source_geometry": row["variants"]["original"]["source_geometry"],
        "target_geometry": row["variants"]["original"]["target_geometry"],
        "artifact": {"metadata": {
            "prepared_sha256": "p", "case_sha256": "c",
            "semantic_geometry": {"source": {}, "target": {}},
        }},
    }
    modules = {
        "routing_capture": SimpleNamespace(canonical_sha256=lambda _value: "wrong"),
        "pair_train": SimpleNamespace(),
        "mesh_rendering": SimpleNamespace(),
        "mesh_campaign": SimpleNamespace(),
        "coverage_stage": SimpleNamespace(),
        "capture_rows": {
            ("x", "original"): capture, ("x", "counterfactual"): capture,
        },
        "prepared_sha256": "p",
    }
    with pytest.raises(execution.RoutingExecutionError, match="semantic crosslink"):
        execution._pair_factory(
            torch,
            row,
            {"original": source, "counterfactual": source},
            runtime=SimpleNamespace(),
            modules=modules,
        )
