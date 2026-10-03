from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def canonical(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


routing = load("routing", HERE / "routing.py")
adapter_api = load("routing_adapter", HERE / "routing_adapter.py")
stage = load("routing_stage", HERE / "routing_stage.py")


def prepared() -> dict:
    return json.loads((HERE / "prepared-v4.json").read_text())


def test_real_prepared_contract_and_mutations() -> None:
    value = prepared()
    stage.validate_prepared(value, canonical)
    value["selection"]["internal_validation_case_ids"][0] = value["selection"][
        "optimization_case_ids"
    ][0]
    body = {key: item for key, item in value.items() if key != "prepared_sha256"}
    value["prepared_sha256"] = canonical(body)
    with pytest.raises(stage.RoutingStageError, match="split"):
        stage.validate_prepared(value, canonical)

    value = prepared()
    value["pairs"][0]["variants"]["original"]["source_geometry"]["content_shape"][0] = 35
    body = {key: item for key, item in value.items() if key != "prepared_sha256"}
    value["prepared_sha256"] = canonical(body)
    with pytest.raises(stage.RoutingStageError, match="geometry"):
        stage.validate_prepared(value, canonical)


def test_pair_runtime_replaces_only_mapping_boundary() -> None:
    calls = []

    class PairRuntime:
        def __init__(self, *values):
            self.values = values

    pair_train = SimpleNamespace(
        PairRuntime=PairRuntime,
        MappedResult=lambda content, cache: SimpleNamespace(content=content, cache=cache),
    )
    base = SimpleNamespace(
        ids=lambda value: value,
        teacher=lambda value: value,
        prefix_mse=lambda *value: value,
        forward_cached_training=lambda *value: value,
        source_fingerprint=None,
    )
    runtime = stage.build_pair_runtime(
        pair_train,
        base,
        map_content=lambda adapter, source, alignment: calls.append(
            (adapter, source.clone(), alignment)
        ) or source + 1,
        content_to_cache=lambda content: content.sum(),
        active_device="cpu",
    )
    mapped = runtime.values[2]("adapter", torch.ones(2, 1, 1), SimpleNamespace(to=lambda _: "plan"))

    assert torch.equal(mapped.content, torch.full((2, 1, 1), 2.0))
    assert float(mapped.cache) == 4
    assert calls[0][0] == "adapter" and calls[0][2] == "plan"


@dataclass
class Variant:
    name: str
    source: torch.Tensor
    alignment: object
    suffix_ids: tuple[int, ...]
    gold_ids: tuple[int, ...]
    metadata: dict


def test_direction_diagnostic_uses_physical_zero_before_adapter() -> None:
    seen = []
    matching = Variant(
        "original", torch.ones(2, 2, 1), object(), (1,), (2, 3),
        {"case_id": "case", "split": "optimization", "category": "lookup"},
    )
    crossed = Variant(
        "counterfactual", torch.full((2, 2, 1), 2.0), object(), (1,), (4, 3),
        {"case_id": "case", "split": "optimization", "category": "lookup"},
    )

    def map_source(_adapter, source, _alignment):
        seen.append(float(source.abs().max()))
        return SimpleNamespace(content=source, cache=float(source.sum()))

    def forward(_ids, cache, keep, _purpose):
        logits = torch.zeros(1, keep, 6)
        logits[..., 2] = cache / 10
        return SimpleNamespace(logits=logits)

    runtime = SimpleNamespace(
        map_source=map_source,
        ids=lambda values: torch.tensor([values]),
        forward_cached_training=forward,
    )
    teacher = SimpleNamespace(logits=torch.zeros(1, 2, 6))
    row = stage.diagnose_direction(
        torch, SimpleNamespace(), runtime, object(), matching, crossed,
        checkpoint_role="fixed", teacher=teacher,
    )

    assert seen == [1.0, 2.0, 0.0]
    assert row["mapped_forward_count"] == 3
    assert row["physical_source_zero_before_adapter"] is True
    assert row["own_exact_eos"] is False
    assert row["physical_source_zero_exact_eos"] is False
    assert row["case_id"] == "case"


class Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dimensions = {"source_layers": 3, "target_layers": 1, "rank": 1}
        self.register_buffer("selected", torch.tensor([0], dtype=torch.long))
        self.register_buffer("x_mean", torch.zeros(1, 1, 2))
        self.register_buffer("x_scale", torch.ones(1, 1, 2))
        self.register_buffer("y_scale", torch.ones(1, 1, 1))
        self.encoder = nn.Parameter(torch.ones(1, 2, 1))

    def align_latent(self, latent, _plan):
        return latent

    def decode(self, latent):
        return latent

    def forward(self, source, plan):
        features = torch.cat((source[self.selected], source[:1]), -1)
        return self.decode(self.align_latent(torch.bmm(features, self.encoder), plan))


def test_stage_requires_initial_cache_and_nll_replay(tmp_path: Path) -> None:
    base = Base()
    source = torch.ones(3, 1, 1)

    class FakeTraining:
        @staticmethod
        def run_routing_arm(_torch, _pair_train, _runtime, adapter, _pairs, schedule, **kwargs):
            with torch.no_grad():
                adapter.base.encoder.add_(1)
            row = {"step": 1, "arm": kwargs["arm"]}
            kwargs["observer"](row)
            return {
                "updates": 128,
                "records": [row] * 128,
                "teacher_forward_count": 256,
                "mapped_forward_count": 512,
                "schedule_case_ids": list(schedule),
                "fresh_optimizer": True,
                "optimizer": {
                    "name": "AdamW", "eps": 1e-6, "foreach": False,
                    "base_lr": 3e-5, "base_weight_decay": 0.01,
                    "router_lr": None, "router_weight_decay": None,
                    "parameter_groups": [{
                        "name": "base_adapter", "lr": 3e-5,
                        "weight_decay": 0.01, "parameter_count": 2,
                    }],
                },
            }

    def manifest(adapter):
        return {
            "sum": float(sum(parameter.detach().sum() for parameter in adapter.parameters()))
        }
    core = {
        "torch": torch,
        "pair_train": SimpleNamespace(),
        "routing_train": FakeTraining,
        "routing": routing,
        "routing_adapter": adapter_api,
        "runtime": SimpleNamespace(),
        "canonical_sha256": canonical,
    }
    initial_ids = []
    for category in stage.CATEGORIES:
        case_id = next(
            row["case_id"] for row in prepared()["pairs"]
            if row["split"] == "optimization" and row["category"] == category
        )
        initial_ids.extend((f"{case_id}:original", f"{case_id}:counterfactual"))
    summary = stage.run_routing_stage(
        tmp_path,
        prepared(),
        [],
        base,
        arm="fixed",
        core=core,
        schedule=prepared()["schedules"]["fixed"],
        initial_direction_ids=initial_ids,
        parity_examples=[(source, object())] * 8,
        cuda_nll_replay=lambda _adapter: {
            "directions": 8, "maximum_abs_nll_delta": 1e-6,
            "cache_exact": True, "passed": True,
            "rows": [
                {
                    "direction_id": direction_id,
                    "cache_exact": True,
                    "parent_own_nll": 1.0,
                    "candidate_own_nll": 1.0 + 1e-6,
                }
                for direction_id in initial_ids
            ],
        },
        parameter_manifest=manifest,
        save_endpoint=lambda _adapter, arm: {
            "path": str(tmp_path / "endpoint.pt"),
            "sha256": "a" * 64,
            "bytes": 1,
            "schema": "learned-source-layer-routing-endpoint/v1",
            "step": 128,
            "arm": arm,
            "parent_checkpoint_sha256": (
                "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b"
            ),
        },
    )

    assert summary["updates"] == 128
    assert summary["initial_output_parity"]["examples"] == 8
    assert summary["route_audit"]["changed_coefficients"] == 0
    assert summary["fresh_optimizer"] is True
    assert (tmp_path / "stage-result.json").is_file()


@pytest.mark.parametrize(
    ("arm", "router_count", "valid"),
    [
        ("fixed", None, True),
        ("routed", 1152, True),
        ("routed", 1151, False),
        ("fixed", 1152, False),
    ],
)
def test_optimizer_audit_is_arm_specific(
    arm: str, router_count: int | None, valid: bool
) -> None:
    groups = [{
        "name": "base_adapter", "lr": 3e-5,
        "weight_decay": 0.01, "parameter_count": 10,
    }]
    if router_count is not None:
        groups.append({
            "name": "source_layer_router", "lr": 3e-3,
            "weight_decay": 0.0, "parameter_count": router_count,
        })
    result = {
        "fresh_optimizer": True,
        "optimizer": {
            "name": "AdamW", "eps": 1e-6, "foreach": False,
            "base_lr": 3e-5, "base_weight_decay": 0.01,
            "router_lr": 3e-3 if router_count is not None else None,
            "router_weight_decay": 0.0 if router_count is not None else None,
            "parameter_groups": groups,
        },
    }
    if valid:
        assert stage._validate_optimizer_audit(result, arm)["fresh_optimizer"] is True
    else:
        with pytest.raises(stage.RoutingStageError, match="optimizer"):
            stage._validate_optimizer_audit(result, arm)
