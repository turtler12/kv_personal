from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from kvt.analysis.cache_semantics_probe import (
    PatchSpec,
    cache_geometry,
    default_patch_specs,
    deltanet_dynamics,
    patch_slot_slice,
    promoted_single_layer_specs,
    scaled_cache_direction,
)


def _slots(offset: float = 0.0):
    base = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4) + offset
    return {
        "k": [base.clone(), None, base.clone() + 1],
        "v": [base.clone() + 2, None, base.clone() + 3],
        "q_pre": [None, base.clone() + 4, None],
        "a": [None, base[..., :1].clone() + 5, None],
    }


def test_patch_slot_slice_is_exact_and_non_mutating() -> None:
    native, mapped = _slots(), _slots(100)
    spec = PatchSpec("patch", ("k",), 0, 1, 1, 3)

    out = patch_slot_slice(native, mapped, spec)

    assert torch.equal(out["k"][0][:, :1], native["k"][0][:, :1])
    assert torch.equal(out["k"][0][:, 1:3], mapped["k"][0][:, 1:3])
    assert torch.equal(out["v"][0], native["v"][0])
    assert torch.equal(native["k"][0], _slots()["k"][0])


def test_patch_slot_slice_skips_layers_where_both_are_absent() -> None:
    native, mapped = _slots(), _slots(100)
    spec = PatchSpec("delta", ("q_pre", "a"), 0, 3, 0, 3)

    out = patch_slot_slice(native, mapped, spec)

    assert out["q_pre"][0] is None and out["q_pre"][2] is None
    assert torch.equal(out["q_pre"][1], mapped["q_pre"][1])
    assert torch.equal(out["a"][1], mapped["a"][1])


@pytest.mark.parametrize("scale,expected", [(0.0, 0.0), (0.5, 50.0), (1.0, 100.0), (1.5, 150.0), (-1.0, -100.0)])
def test_scaled_cache_direction_supports_interpolation_and_extrapolation(scale: float, expected: float) -> None:
    out = scaled_cache_direction(_slots(), _slots(100), scale)
    assert float(out["k"][0][0, 0, 0]) == pytest.approx(expected)


def test_cache_geometry_reports_delta_and_cosine() -> None:
    native = {"k": [torch.tensor([[[3.0, 4.0]]])]}
    mapped = {"k": [torch.tensor([[[6.0, 8.0]]])]}

    row = cache_geometry(native, mapped)[0]

    assert row.slot == "k" and row.layer == 0 and row.tokens == 1 and row.width == 2
    assert row.native_rms == pytest.approx((25 / 2) ** 0.5)
    assert row.delta_rms == pytest.approx((25 / 2) ** 0.5)
    assert row.relative_delta == pytest.approx(1.0)
    assert row.cosine == pytest.approx(1.0)


def test_deltanet_dynamics_uses_receiver_parameters_and_reports_mapped_delta() -> None:
    linear_attn = SimpleNamespace(
        A_log=torch.log(torch.tensor([2.0, 0.5])),
        dt_bias=torch.tensor([0.25, -0.5]),
    )
    receiver = SimpleNamespace(kind="qwen3_5", _layers=lambda: [SimpleNamespace(linear_attn=linear_attn)])
    native = {
        "a": [torch.tensor([[[-0.25, 0.5], [0.75, -0.5]]])],
        "b": [torch.tensor([[[0.0, -10.0], [10.0, 0.0]]])],
    }
    mapped = {
        "a": [native["a"][0] + 0.5],
        "b": [native["b"][0] + 1.0],
    }

    row = deltanet_dynamics(receiver, native, mapped)[0]

    native_g = -linear_attn.A_log.float().exp() * torch.nn.functional.softplus(
        native["a"][0].float() + linear_attn.dt_bias
    )
    mapped_g = -linear_attn.A_log.float().exp() * torch.nn.functional.softplus(
        mapped["a"][0].float() + linear_attn.dt_bias
    )
    native_beta = native["b"][0].sigmoid()
    mapped_beta = mapped["b"][0].sigmoid()
    assert row.layer == 0 and row.tokens == 2 and row.heads == 2
    assert row.beta.native.mean == pytest.approx(float(native_beta.mean()))
    assert row.beta.mapped_minus_native.mean == pytest.approx(float((mapped_beta - native_beta).mean()))
    assert row.retention.native.q50 == pytest.approx(float(torch.quantile(native_g.exp().double(), 0.5)))
    native_half_life = torch.log(torch.tensor(0.5)) / native_g
    mapped_half_life = torch.log(torch.tensor(0.5)) / mapped_g
    assert row.half_life_tokens.native.mean == pytest.approx(float(native_half_life.mean()))
    assert row.half_life_tokens.mapped_minus_native.mean == pytest.approx(
        float((mapped_half_life - native_half_life).mean())
    )
    assert row.beta.native.fraction_le_0_01 == pytest.approx(0.25)
    assert row.beta.native.fraction_ge_0_99 == pytest.approx(0.25)


def test_deltanet_dynamics_returns_empty_for_generic_or_incomplete_adapters() -> None:
    slots = {"a": [torch.zeros(1, 1, 1)], "b": [torch.zeros(1, 1, 1)]}

    assert deltanet_dynamics(SimpleNamespace(kind="generic"), slots, slots) == []
    assert deltanet_dynamics(SimpleNamespace(kind="qwen3_5"), slots, slots) == []
    assert deltanet_dynamics(SimpleNamespace(kind="qwen3_5", _layers=lambda: []), slots, slots) == []


def test_default_specs_cover_slots_groups_blocks_positions_and_both_directions() -> None:
    specs = default_patch_specs(_slots(), cache_len=3, context_len=2, block_size=2, position_bins=2)
    names = {spec.name for spec in specs}

    assert "native<-mapped:slots=k" in names
    assert "native<-mapped:slots=attention" in names
    assert "native<-mapped:slots=delta" in names
    assert "mapped<-native:all_layers=[0,2)" in names
    assert "native<-mapped:context_positions=[0,1)" in names
    assert "mapped<-native:native_suffix_positions=[2,3)" in names


def test_single_layer_specs_only_emit_live_group_layers() -> None:
    specs = promoted_single_layer_specs(_slots(), [("attention", ("k", "v")), ("delta", ("q_pre", "a"))])
    names = {spec.name for spec in specs}

    assert "native<-mapped:slots=attention,layer=0" in names
    assert "native<-mapped:slots=attention,layer=2" in names
    assert "native<-mapped:slots=attention,layer=1" not in names
    assert "mapped<-native:slots=delta,layer=1" in names
    assert "mapped<-native:slots=delta,layer=0" not in names


def test_patch_rejects_unknown_slot_and_bad_ranges() -> None:
    with pytest.raises(ValueError, match="unknown slots"):
        patch_slot_slice(_slots(), _slots(1), PatchSpec("bad", ("nope",), 0, 1, 0, 1))
    with pytest.raises(ValueError, match="layer range"):
        patch_slot_slice(_slots(), _slots(1), PatchSpec("bad", ("k",), 0, 4, 0, 1))
    with pytest.raises(ValueError, match="position range"):
        patch_slot_slice(_slots(), _slots(1), PatchSpec("bad", ("k",), 0, 1, 0, 4))
