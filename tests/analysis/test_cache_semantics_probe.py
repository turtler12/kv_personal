from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from kvt.analysis.cache_semantics_probe import (
    PatchSpec,
    behavioral_mediation_names,
    cache_geometry,
    default_patch_specs,
    deltanet_dynamics,
    endpoint_labels,
    identity_stage1_mapper,
    main,
    patch_slot_slice,
    promoted_single_layer_specs,
    resolve_causal_slot_groups,
    scaled_cache_direction,
    scan_item,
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


def _deltanet_slots():
    base = torch.zeros(1, 3, 2)
    return {
        "k": [base.clone(), None, base.clone()],
        "v": [base.clone(), None, base.clone()],
        "q_pre": [None, base.clone(), None],
        "k_pre": [None, base.clone(), None],
        "v_pre": [None, base.clone(), None],
        "a": [None, base[..., :1].clone(), None],
        "b": [None, base[..., :1].clone(), None],
    }


def test_deltanet_causal_groups_resolve_to_exact_slots() -> None:
    groups = dict(resolve_causal_slot_groups(
        _deltanet_slots(),
        ("content", "dynamics", "core_content", "core_content_plus_dynamics"),
        kind="single-layer",
    ))

    assert groups == {
        "content": ("q_pre", "k_pre", "v_pre"),
        "dynamics": ("a", "b"),
        "core_content": ("v_pre",),
        "core_content_plus_dynamics": ("v_pre", "a", "b"),
    }


@pytest.mark.parametrize("kind", ["block", "single-layer"])
def test_deltanet_causal_groups_reject_absent_constituent_slots(kind: str) -> None:
    with pytest.raises(ValueError, match=rf"unknown or empty {kind} groups.*content"):
        resolve_causal_slot_groups(_slots(), ("content",), kind=kind)


def test_default_specs_generate_deltanet_whole_cache_and_interaction_blocks() -> None:
    specs = default_patch_specs(
        _deltanet_slots(), cache_len=3, context_len=2, block_size=2, position_bins=2,
        block_groups=("content", "dynamics", "core_content", "core_content_plus_dynamics"),
    )
    by_name = {spec.name: spec for spec in specs}

    expected = {
        "content": ("q_pre", "k_pre", "v_pre"),
        "dynamics": ("a", "b"),
        "core_content": ("v_pre",),
        "core_content_plus_dynamics": ("v_pre", "a", "b"),
    }
    for group, slots in expected.items():
        assert by_name[f"native<-mapped:slots={group}"].slots == slots
        block = by_name[f"mapped<-native:slots={group},layers=[0,2)"]
        assert block.slots == slots
        assert block.kind == "block"

    single_layer = promoted_single_layer_specs(
        _deltanet_slots(), list(resolve_causal_slot_groups(
            _deltanet_slots(), tuple(expected), kind="single-layer",
        )),
    )
    single_by_name = {spec.name: spec for spec in single_layer}
    for group, slots in expected.items():
        spec = single_by_name[f"native<-mapped:slots={group},layer=1"]
        assert spec.slots == slots
        assert spec.layer_start == 1 and spec.layer_stop == 2


def test_default_specs_cover_slots_groups_blocks_positions_and_both_directions() -> None:
    specs = default_patch_specs(_slots(), cache_len=3, context_len=2, block_size=2, position_bins=2)
    names = {spec.name for spec in specs}

    assert "native<-mapped:slots=k" in names
    assert "native<-mapped:slots=attention" in names
    assert "native<-mapped:slots=delta" in names
    assert "mapped<-native:all_layers=[0,2)" in names
    assert "native<-mapped:context_positions=[0,1)" in names
    assert "mapped<-native:native_suffix_positions=[2,3)" in names


def test_default_specs_can_limit_layer_blocks_to_v_pre() -> None:
    slots = {**_slots(), "v_pre": [torch.zeros(1, 3, 2), None, torch.ones(1, 3, 2)]}
    specs = default_patch_specs(
        slots, cache_len=3, context_len=2, block_size=2, position_bins=2, block_groups=("v_pre",),
    )
    blocks = [spec for spec in specs if spec.kind == "block"]

    assert {spec.name for spec in blocks} == {
        "native<-mapped:slots=v_pre,layers=[0,2)",
        "native<-mapped:slots=v_pre,layers=[2,3)",
        "mapped<-native:slots=v_pre,layers=[0,2)",
        "mapped<-native:slots=v_pre,layers=[2,3)",
    }
    assert all(spec.slots == ("v_pre",) for spec in blocks)


def test_default_specs_reject_unknown_block_group() -> None:
    with pytest.raises(ValueError, match="unknown or empty block groups"):
        default_patch_specs(
            _slots(), cache_len=3, context_len=2, block_size=2, position_bins=2, block_groups=("v_pre",),
        )


def test_default_specs_can_bin_exact_c002_suffix_positions() -> None:
    specs = default_patch_specs(
        _slots(), cache_len=68, context_len=27, block_size=2, position_bins=2, suffix_position_bins=4,
    )
    suffix_specs = [
        spec for spec in specs
        if spec.base == "native" and ":native_suffix_positions=" in spec.name
    ]

    assert [(spec.position_start, spec.position_stop) for spec in suffix_specs] == [
        (27, 37), (37, 47), (47, 58), (58, 68),
    ]
    assert suffix_specs[0].name == "native<-mapped:native_suffix_positions=[27,37)"
    assert suffix_specs[-1].name == "native<-mapped:native_suffix_positions=[58,68)"


def test_default_specs_reject_nonpositive_suffix_position_bins() -> None:
    with pytest.raises(ValueError, match="suffix_position_bins"):
        default_patch_specs(
            _slots(), cache_len=68, context_len=27, block_size=2, position_bins=2, suffix_position_bins=0,
        )


def test_single_layer_specs_only_emit_live_group_layers() -> None:
    specs = promoted_single_layer_specs(_slots(), [("attention", ("k", "v")), ("delta", ("q_pre", "a"))])
    names = {spec.name for spec in specs}

    assert "native<-mapped:slots=attention,layer=0" in names
    assert "native<-mapped:slots=attention,layer=2" in names
    assert "native<-mapped:slots=attention,layer=1" not in names
    assert "mapped<-native:slots=delta,layer=1" in names
    assert "mapped<-native:slots=delta,layer=0" not in names


def test_behavioral_mediation_selects_promoted_conditions_and_final_suffix_bin() -> None:
    specs = [
        PatchSpec("native<-mapped:slots=v_pre", ("v_pre",), 0, 64, 0, 68, base="native"),
        PatchSpec("native<-mapped:slots=v_pre,layer=60", ("v_pre",), 60, 61, 0, 68, base="native"),
        PatchSpec("native<-mapped:slots=v_pre,layer=62", ("v_pre",), 62, 63, 0, 68, base="native"),
        PatchSpec("native<-mapped:native_suffix_positions=[27,47)", ("v_pre",), 0, 64, 27, 47,
                  base="native"),
        PatchSpec("native<-mapped:native_suffix_positions=[47,68)", ("v_pre",), 0, 64, 47, 68,
                  base="native"),
    ]

    assert behavioral_mediation_names(specs) == (
        "native",
        "mapped",
        "native<-mapped:slots=v_pre",
        "native<-mapped:slots=v_pre,layer=60",
        "native<-mapped:slots=v_pre,layer=62",
        "native<-mapped:native_suffix_positions=[47,68)",
    )


def test_patch_rejects_unknown_slot_and_bad_ranges() -> None:
    with pytest.raises(ValueError, match="unknown slots"):
        patch_slot_slice(_slots(), _slots(1), PatchSpec("bad", ("nope",), 0, 1, 0, 1))
    with pytest.raises(ValueError, match="layer range"):
        patch_slot_slice(_slots(), _slots(1), PatchSpec("bad", ("k",), 0, 4, 0, 1))
    with pytest.raises(ValueError, match="position range"):
        patch_slot_slice(_slots(), _slots(1), PatchSpec("bad", ("k",), 0, 1, 0, 4))


def test_identity_stage1_mapper_copies_only_matching_source_slots() -> None:
    source = _slots()

    mapped = identity_stage1_mapper(("v", "missing", "k"))(source)

    assert list(mapped) == ["v", "k"]
    assert mapped["v"] is not source["v"]
    assert mapped["k"] is not source["k"]
    assert all(got is want for got, want in zip(mapped["v"], source["v"], strict=True))
    assert all(got is want for got, want in zip(mapped["k"], source["k"], strict=True))


@pytest.mark.parametrize(
    "selection,expected",
    [
        ("native-identity", ("receiver-native", "identity-stage-1")),
        ("identity-final", ("identity-stage-1", "final-learned-stage-2")),
        ("native-final", ("receiver-native", "final-learned-stage-2")),
    ],
)
def test_endpoint_labels_validate_selection(selection: str, expected: tuple[str, str]) -> None:
    assert endpoint_labels(selection) == expected


def test_endpoint_labels_reject_unknown_selection() -> None:
    with pytest.raises(ValueError, match="unknown endpoint selection"):
        endpoint_labels("identity-native")


def test_main_defaults_to_backward_compatible_native_final(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_run_scan(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {})

    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.run_scan", fake_run_scan)

    assert main(["--pair", "pair", "--map", "map", "--item-id", "item"]) == 0
    assert captured["endpoint_selection"] == "native-final"
    assert captured["endpoint_only"] is False
    assert captured["scales"] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    assert captured["single_layer_groups"] == ["all", "attention", "delta"]
    assert captured["block_groups"] == ["all"]
    assert captured["forced_first_token_source"] is None
    assert captured["forced_first_token_id"] is None


def test_main_forwards_forced_first_token_source(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_run_scan(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {})

    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.run_scan", fake_run_scan)

    assert main([
        "--pair", "pair", "--map", "map", "--item-id", "item", "--behavioral-mediation",
        "--force-first-token-from", "native<-mapped:slots=v_pre",
    ]) == 0
    assert captured["forced_first_token_source"] == "native<-mapped:slots=v_pre"
    assert captured["forced_first_token_id"] is None


def test_main_requires_behavioral_mediation_for_forced_token() -> None:
    with pytest.raises(SystemExit):
        main([
            "--pair", "pair", "--map", "map", "--item-id", "item", "--force-first-token-id", "7",
        ])


def test_main_endpoint_only_forwards_empty_scan_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_run_scan(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {})

    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.run_scan", fake_run_scan)

    assert main([
        "--pair", "pair", "--map", "map", "--item-id", "item", "--endpoint-only",
        "--endpoints", "identity-final", "--target-token-id", "7",
    ]) == 0
    assert captured["endpoint_only"] is True
    assert captured["endpoint_selection"] == "identity-final"
    assert captured["target_ids"] == [7]
    assert captured["scales"] == []
    assert captured["single_layer_groups"] == []
    assert captured["block_groups"] == []


@pytest.mark.parametrize("option", ["--scale=0.5", "--block-size=4", "--behavioral-mediation"])
def test_main_endpoint_only_rejects_explicit_scan_options(option: str) -> None:
    with pytest.raises(SystemExit):
        main(["--pair", "pair", "--map", "map", "--item-id", "item", "--endpoint-only", option])


def test_scan_item_endpoint_only_emits_endpoints_and_cheap_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    native = {"k": [torch.tensor([[[1.0]]])]}
    mapped = {"k": [torch.tensor([[[2.0]]])]}
    endpoint_caches = {"receiver-native": native, "final-learned-stage-2": mapped}

    class Tokenizer:
        def __len__(self) -> int:
            return 4

        def decode(self, ids, skip_special_tokens=False):
            return f"token-{ids[0]}"

    class Receiver:
        tok = Tokenizer()
        dtype = torch.float32
        input_device = torch.device("cpu")

        @staticmethod
        def to_slots(cache):
            return cache

        @staticmethod
        def clone_cache(cache):
            return cache

        @staticmethod
        def from_slots(slots, positions, dtype, frozen):
            return slots

    def fake_build_endpoint_cache(source, receiver, mapper, ids, context_len, endpoint, **kwargs):
        return endpoint_caches[endpoint]

    def fake_next_logits(receiver, cache, last, position):
        return torch.tensor([1.0, 4.0, 3.0, 2.0]) if cache is native else torch.tensor([4.0, 1.0, 2.0, 3.0])

    def forbidden(*args, **kwargs):
        raise AssertionError("endpoint-only mode entered an expensive scan path")

    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.build_endpoint_cache", fake_build_endpoint_cache)
    monkeypatch.setattr("kvt.analysis.cache_semantics_probe._mapped_intervention_slots", lambda receiver, a, b: (a, b))
    monkeypatch.setattr("kvt.analysis.cache_semantics_probe._next_logits", fake_next_logits)
    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.default_patch_specs", forbidden)
    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.scaled_cache_direction", forbidden)
    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.resolve_causal_slot_groups", forbidden)
    monkeypatch.setattr("kvt.analysis.cache_semantics_probe.deltanet_dynamics", lambda receiver, a, b: ["dynamics"])

    result = scan_item(
        object(), Receiver(), object(), SimpleNamespace(ids=(10, 11, 12), context_len=1), "item", "prompt",
        map_dtype=torch.float32, head=None, top_k=2, target_ids=[2], scales=[0.5], block_size=1,
        position_bins=1, single_layer_groups=["all"], endpoint_only=True,
    )

    assert [row.name for row in result.conditions] == ["native", "mapped"]
    assert result.conditions[0].target_token_ids == [0, 1, 2, 3]
    assert result.conditions[1].target_token_ids == [0, 1, 2, 3]
    assert result.geometry == cache_geometry(native, mapped)
    assert result.deltanet_dynamics == ["dynamics"]
    assert result.behavioral_mediation == []
