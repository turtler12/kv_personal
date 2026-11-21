from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from kvt.analysis.cache_layerwise_semantics_probe import (
    DEFAULT_CONDITIONS,
    LayerReadout,
    capture_layer_residuals,
    main,
    project_logit_lens,
    promoted_condition_slots,
    require_qwen35_receiver,
    summarize_mapped_minus_native,
)


class _Tokenizer:
    def __len__(self) -> int:
        return 4

    def decode(self, ids, *, skip_special_tokens=False):
        del skip_special_tokens
        return f"t{ids[0]}"


class _Layer(nn.Module):
    def __init__(self, amount: float) -> None:
        super().__init__()
        self.amount = amount

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.amount


class _Receiver:
    kind = "qwen3_5"
    input_device = torch.device("cpu")

    def __init__(self) -> None:
        layers = nn.ModuleList([_Layer(1.0), _Layer(2.0), _Layer(3.0)])
        norm = nn.LayerNorm(2, elementwise_affine=False)
        head = nn.Linear(2, 4, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]))
        self.model = SimpleNamespace(model=SimpleNamespace(layers=layers, norm=norm), lm_head=head)
        self.tok = _Tokenizer()
        self.seen_position_ids = None

    @staticmethod
    def clone_cache(cache):
        return deepcopy(cache)

    def forward(self, ids, cache, *, position_ids, logits_to_keep=1):
        del cache, logits_to_keep
        self.seen_position_ids = position_ids.clone()
        hidden = torch.cat([ids.float(), -ids.float()], dim=-1)
        for layer in self.model.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=torch.zeros(1, 1, 4))


def _row(layer: int, logit: float, probability: float, margin: float) -> LayerReadout:
    return LayerReadout(
        layer=layer,
        target_token_ids=[1],
        target_token_texts=["t1"],
        target_logits=[logit],
        target_probabilities=[probability],
        semantic_margins=[margin],
        pairwise_target_margins={},
        top_token_ids=[1],
        top_token_texts=["t1"],
        top_logits=[logit],
        top_probabilities=[probability],
    )


def test_hook_capture_clones_every_layer_and_uses_explicit_position_ids() -> None:
    receiver = _Receiver()

    residuals = capture_layer_residuals(receiver, {"mutable": []}, torch.tensor([[2]]), 17)

    assert receiver.seen_position_ids.tolist() == [[17]]
    assert len(residuals) == 3
    assert [row.tolist() for row in residuals] == [[[3.0, -1.0]], [[5.0, 1.0]], [[8.0, 4.0]]]
    assert all(not row.requires_grad for row in residuals)


def test_projection_applies_final_norm_and_head_and_reports_margins() -> None:
    receiver = _Receiver()

    rows = project_logit_lens(receiver, [torch.tensor([[3.0, 1.0]])], target_ids=[0, 1], top_k=2)

    expected_logits = receiver.model.lm_head(receiver.model.model.norm(torch.tensor([[3.0, 1.0]])))[0].detach()
    assert rows[0].target_logits == pytest.approx([float(expected_logits[0]), float(expected_logits[1])])
    assert rows[0].top_token_ids == [0, 3]
    assert rows[0].semantic_margins[0] == pytest.approx(float(expected_logits[0] - expected_logits[3]))
    assert rows[0].pairwise_target_margins["0-1"] == pytest.approx(float(expected_logits[0] - expected_logits[1]))
    assert sum(rows[0].top_probabilities) < 1.0


def test_mapped_minus_native_summary_finds_peak_and_change_point() -> None:
    native = [_row(i, 0.0, 0.1, -1.0) for i in range(4)]
    mapped = [_row(0, 0.0, 0.1, -1.0), _row(1, 1.0, 0.2, 0.0),
              _row(2, 5.0, 0.7, 3.0), _row(3, 4.0, 0.6, 2.0)]

    summary = summarize_mapped_minus_native(native, mapped)[0]

    assert summary.logit == [0.0, 1.0, 5.0, 4.0]
    assert summary.peak_layer == 2
    assert summary.peak_logit_delta == 5.0
    assert summary.change_point_layer == 2
    assert summary.largest_step == 4.0


def test_generic_and_malformed_receivers_are_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="only Qwen3.5 receivers"):
        require_qwen35_receiver(SimpleNamespace(kind="generic"))
    with pytest.raises(ValueError, match="unsupported Qwen3.5 receiver layout"):
        require_qwen35_receiver(SimpleNamespace(kind="qwen3_5", model=SimpleNamespace()))


def test_full_promoted_groups_patch_exact_slots_and_preserve_alias_names() -> None:
    slot_names = ("q_pre", "k_pre", "v_pre", "a", "b", "other")
    native = {
        name: [torch.full((1, 3, 1), float(index)) for _ in range(2)]
        for index, name in enumerate(slot_names)
    }
    mapped = {
        name: [torch.full((1, 3, 1), float(index + 10)) for _ in range(2)]
        for index, name in enumerate(slot_names)
    }
    original = deepcopy(native)
    names = [
        "full-content",
        "full-dynamics",
        "full-delta",
        "full-core-content",
        "full-core-content-plus-dynamics",
    ]

    conditions = promoted_condition_slots(native, mapped, cache_len=3, context_len=1, names=names)

    expected = {
        "full-content": {"q_pre", "k_pre", "v_pre"},
        "full-dynamics": {"a", "b"},
        "full-delta": {"q_pre", "k_pre", "v_pre", "a", "b"},
        "full-core-content": {"v_pre"},
        "full-core-content-plus-dynamics": {"v_pre", "a", "b"},
    }
    assert [name for name, _, _ in conditions] == names
    for name, slots, patch in conditions:
        assert patch is not None
        assert patch.name == name
        assert set(patch.slots) == expected[name]
        assert (patch.layer_start, patch.layer_stop) == (0, 2)
        assert (patch.position_start, patch.position_stop) == (0, 3)
        for slot in slot_names:
            source = mapped if slot in expected[name] else native
            assert all(torch.equal(actual, wanted) for actual, wanted in zip(slots[slot], source[slot], strict=True))
    for slot in slot_names:
        assert all(torch.equal(actual, wanted) for actual, wanted in zip(native[slot], original[slot], strict=True))


def test_default_conditions_are_the_complete_bounded_set(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_run_scan(*args, **kwargs):
        del args
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {"approximation_notice": "approximate"})

    monkeypatch.setattr("kvt.analysis.cache_layerwise_semantics_probe.run_scan", fake_run_scan)

    assert main([
        "--pair", "pair", "--map", "map", "--item-id", "C002", "--target-token-id", "7",
    ]) == 0
    assert captured["condition_names"] == list(DEFAULT_CONDITIONS)
    assert set(captured["condition_names"]) >= {
        "full-content",
        "full-dynamics",
        "full-delta",
        "full-core-content",
        "full-core-content-plus-dynamics",
    }


def test_main_forwards_item_targets_top_k_and_promoted_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_run_scan(*args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {"approximation_notice": "approximate"})

    monkeypatch.setattr("kvt.analysis.cache_layerwise_semantics_probe.run_scan", fake_run_scan)

    assert main([
        "--pair", "pair", "--map", "map", "--item-id", "C002", "--target-token-id", "7",
        "--target-token-id", "9", "--top-k", "5", "--condition", "full-v_pre",
    ]) == 0
    assert captured["args"] == ("pair", "map", ["C002"])
    assert captured["target_ids"] == [7, 9]
    assert captured["top_k"] == 5
    assert captured["condition_names"] == ["native", "mapped", "full-v_pre"]
