from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "normalization_intervention_under_test", HERE / "normalization_intervention.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TinyAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Parameter(
            torch.arange(40 * 4 * 3, dtype=torch.float32).reshape(40, 4, 3)
        )
        self.decoder = nn.Parameter(
            torch.arange(40 * 3 * 3, dtype=torch.float32).reshape(40, 3, 3)
        )
        self.bias = nn.Parameter(
            torch.arange(120, dtype=torch.float32).reshape(40, 1, 3)
        )
        self.residual_down = nn.Parameter(torch.full((40, 3, 2), 0.5))
        self.residual_up = nn.Parameter(torch.full((40, 2, 3), -0.5))
        self.register_buffer("selected", torch.arange(40, dtype=torch.int64))
        self.register_buffer("x_mean", torch.full((40, 1, 4096), -7.0))
        self.register_buffer("x_scale", torch.full((40, 1, 4096), 3.0))
        self.register_buffer("y_mean", torch.full((40, 1, 3), 5.0))
        self.register_buffer("y_scale", torch.full((40, 1, 3), 2.0))


def common_state(module: ModuleType) -> dict[str, torch.Tensor]:
    adapter = TinyAdapter()
    state = {
        name: value.detach().clone() for name, value in adapter.state_dict().items()
    }
    state["selected"] = torch.tensor(module.NORMALIZED_DEPTH_MAP, dtype=torch.int64)
    return state


def captures(tokens: int = 3) -> list[dict[str, Any]]:
    rows = []
    layer = torch.arange(36, dtype=torch.float32).view(36, 1, 1) * 100.0
    position = torch.arange(tokens, dtype=torch.float32).view(1, tokens, 1) * 4.0
    coordinate = torch.arange(2048, dtype=torch.float32).view(1, 1, 2048) / 32.0
    for case in range(32):
        source = (layer + position + coordinate) * (1.0 + case / 16.0) + case * 3.0
        rows.append(
            {
                "case_id": f"case-{case:02d}",
                "input_ids": [case * 1000 + index for index in range(tokens)],
                "source": source,
            }
        )
    return rows


def test_estimator_matches_known_source_only_corrected_statistics() -> None:
    module = load()
    rows = captures()
    x_mean, x_scale, proof = module.estimate_x_statistics(rows, torch=torch)

    target_layer = 5
    source_layer = module.DIRECT_MAP[target_layer]
    expected = torch.cat(
        [
            torch.cat((row["source"][source_layer], row["source"][0]), dim=-1)
            for row in rows
        ],
        dim=0,
    ).float()
    assert torch.equal(x_mean[target_layer], expected.mean(0, keepdim=True))
    assert torch.equal(
        x_scale[target_layer],
        expected.std(0, correction=1, keepdim=True).clamp_min(0.01),
    )
    assert x_mean.dtype == x_scale.dtype == torch.float32
    assert proof["sampled_rows"] == 32 * 3
    assert proof["sampled_rows_per_case"] == [3] * 32
    assert proof["target_values_consumed"] is False
    assert proof["features"] == "cat(selected_source_layer,source_layer_0)"
    assert proof["statistics_device"] == "cpu"
    assert proof["statistics_shape"] == [40, 1, 4096]
    assert proof["case_ids_in_order"] == [row["case_id"] for row in rows]

    constant_rows = captures()
    for row in constant_rows:
        row["source"][:, :, 0] = 4.0
    _, constant_scale, _ = module.estimate_x_statistics(constant_rows, torch=torch)
    assert torch.equal(constant_scale[:, :, 0], torch.full((40, 1), 0.01))
    assert torch.equal(constant_scale[:, :, 2048], torch.full((40, 1), 0.01))


def test_builds_three_independent_strict_arms_with_exact_change_allowlist() -> None:
    module = load()
    state = common_state(module)
    before = {name: value.clone() for name, value in state.items()}
    arms, proof = module.build_intervention_arms(
        TinyAdapter, state, captures(), torch=torch
    )

    assert list(arms) == [module.ARM_A, module.ARM_B, module.ARM_C]
    assert len({id(adapter) for adapter in arms.values()}) == 3
    assert torch.equal(
        arms[module.ARM_A].selected,
        torch.tensor(module.NORMALIZED_DEPTH_MAP, dtype=torch.int64),
    )
    direct = torch.tensor(module.DIRECT_MAP, dtype=torch.int64)
    assert torch.equal(arms[module.ARM_B].selected, direct)
    assert torch.equal(arms[module.ARM_C].selected, direct)
    assert torch.equal(arms[module.ARM_B].x_mean, state["x_mean"])
    assert torch.equal(arms[module.ARM_B].x_scale, state["x_scale"])
    assert not torch.equal(arms[module.ARM_C].x_mean, state["x_mean"])
    assert not torch.equal(arms[module.ARM_C].x_scale, state["x_scale"])
    for arm in arms.values():
        for name in ("encoder", "decoder", "bias", "residual_down", "residual_up"):
            assert torch.equal(getattr(arm, name), state[name])
        assert torch.equal(arm.y_mean, state["y_mean"])
        assert torch.equal(arm.y_scale, state["y_scale"])
    assert proof["changed_state_entries"] == {
        module.ARM_A: [],
        module.ARM_B: ["selected"],
        module.ARM_C: ["selected", "x_mean", "x_scale"],
        "direct_map_to_recalibrated": ["x_mean", "x_scale"],
    }
    assert proof["optimizer_constructed"] is False
    assert proof["statistics_device"] == "cpu"
    assert proof["arms_evaluation_mode"] is True
    assert proof["all_parameters_frozen"] is True
    assert proof["all_parameter_weights_unchanged"] is True
    assert proof["direct_map_shared_by_arms_b_and_c"] is True
    assert proof["selected_entry_unchanged_layers"] == [0, 24, 30, 39]
    assert proof["recalibrated_x_mean_changed_layers"] == list(range(40))
    assert proof["recalibrated_x_scale_changed_layers"] == list(range(40))
    assert proof["normalization_changes_extend_beyond_map_changed_layers"] is True
    assert proof["arm_a_to_c_jointly_changes_map_and_input_statistics"] is True
    assert all(torch.equal(state[name], before[name]) for name in state)
    assert all(not arm.training for arm in arms.values())
    assert all(
        not parameter.requires_grad
        for arm in arms.values()
        for parameter in arm.parameters()
    )

    arms[module.ARM_A].encoder.data.zero_()
    assert not torch.equal(arms[module.ARM_A].encoder, arms[module.ARM_B].encoder)
    assert torch.equal(arms[module.ARM_B].encoder, arms[module.ARM_C].encoder)


def test_fixed_linspace_cap_and_calibration_order_binding() -> None:
    module = load()
    indices = module._sample_indices(513, torch=torch)
    assert indices.device.type == "cpu"
    assert len(indices) == 512
    assert indices[0].item() == 0
    assert indices[-1].item() == 512

    rows = captures()
    _, _, proof = module.estimate_x_statistics(rows, torch=torch)
    reversed_rows = list(reversed(rows))
    _, _, reversed_proof = module.estimate_x_statistics(reversed_rows, torch=torch)
    assert reversed_proof["case_ids_in_order"] == list(
        reversed(proof["case_ids_in_order"])
    )
    assert (
        reversed_proof["calibration_order_sha256"] != proof["calibration_order_sha256"]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "count",
        "duplicate_case",
        "duplicate_input_ids",
        "target_peek",
        "empty",
        "input_length",
        "nonfinite",
        "too_few_layers",
        "mixed_width",
        "requires_grad",
        "wrong_device",
        "mixed_device",
    ],
)
def test_rejects_invalid_or_outcome_bearing_captures(mutation: str) -> None:
    module = load()
    rows = captures()
    if mutation == "count":
        rows.pop()
    elif mutation == "duplicate_case":
        rows[1]["case_id"] = rows[0]["case_id"]
    elif mutation == "duplicate_input_ids":
        rows[1]["input_ids"] = rows[0]["input_ids"]
    elif mutation == "target_peek":
        rows[0]["target"] = torch.zeros(40, 3, 3)
    elif mutation == "empty":
        rows[0]["input_ids"] = []
        rows[0]["source"] = torch.empty(36, 0, 2)
    elif mutation == "input_length":
        rows[0]["input_ids"].pop()
    elif mutation == "nonfinite":
        rows[0]["source"][0, 0, 0] = float("nan")
    elif mutation == "too_few_layers":
        rows[0]["source"] = rows[0]["source"][:35]
    elif mutation == "mixed_width":
        rows[0]["source"] = rows[0]["source"][:, :, :2047]
    elif mutation == "requires_grad":
        rows[0]["source"].requires_grad_(True)
    elif mutation == "wrong_device":
        for row in rows:
            row["source"] = torch.empty(36, 3, 2048, device="meta")
    else:
        rows[0]["source"] = torch.empty(36, 3, 2048, device="meta")
    with pytest.raises(module.NormalizationInterventionError):
        module.estimate_x_statistics(rows, torch=torch)


def test_rejects_wrong_common_map_reused_factory_and_buffer_shape() -> None:
    module = load()
    state = common_state(module)
    wrong = copy.deepcopy(state)
    wrong["selected"][0] = 1
    with pytest.raises(module.NormalizationInterventionError, match="normalized-depth"):
        module.build_intervention_arms(TinyAdapter, wrong, captures(), torch=torch)

    shared = TinyAdapter()
    with pytest.raises(module.NormalizationInterventionError, match="reused"):
        module.build_intervention_arms(lambda: shared, state, captures(), torch=torch)

    class WrongStats(TinyAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.x_mean = torch.zeros(40, 1, 4095)

    wrong_state = {
        name: value.clone() for name, value in WrongStats().state_dict().items()
    }
    wrong_state["selected"] = torch.tensor(module.NORMALIZED_DEPTH_MAP)
    with pytest.raises(module.NormalizationInterventionError):
        module.build_intervention_arms(WrongStats, wrong_state, captures(), torch=torch)


def test_rejects_adapter_that_cannot_enter_evaluation_mode() -> None:
    module = load()

    class TrainLockedAdapter(TinyAdapter):
        def train(self, mode: bool = True) -> TrainLockedAdapter:
            del mode
            return self

    with pytest.raises(module.NormalizationInterventionError, match="evaluation mode"):
        module.build_intervention_arms(
            TrainLockedAdapter, common_state(module), captures(), torch=torch
        )
