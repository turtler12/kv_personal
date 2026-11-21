from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from kvt.analysis.cache_trajectory_probe import (
    ConditionSpec,
    SamplingConfig,
    generate_reference,
    main,
    promoted_condition_slots,
    teacher_force,
)


def _slots(offset: float = 0.0):
    base = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4) + offset
    v_pre = [None] * 63
    v_pre[60] = base.clone() + 60
    v_pre[62] = base.clone() + 62
    return {
        "k": [base.clone() for _ in range(63)],
        "q_pre": [base.clone() + 10 for _ in range(63)],
        "k_pre": [base.clone() + 20 for _ in range(63)],
        "v_pre": v_pre,
        "a": [base.clone() + 30 for _ in range(63)],
        "b": [base.clone() + 40 for _ in range(63)],
    }


def test_promoted_conditions_are_exact_and_do_not_mutate_inputs() -> None:
    native, mapped = _slots(), _slots(100)
    original = native["v_pre"][60].clone()

    conditions = promoted_condition_slots(native, mapped, context_len=1, cache_len=3)

    assert list(conditions) == [
        "native",
        "mapped",
        "full-v_pre",
        "v_pre-layer-60",
        "v_pre-layer-62",
        "terminal-suffix",
        "full-content",
        "full-dynamics",
        "full-delta",
        "full-core-content",
        "full-core-content-plus-dynamics",
    ]
    assert torch.equal(conditions["full-v_pre"][0]["v_pre"][60], mapped["v_pre"][60])
    assert torch.equal(conditions["v_pre-layer-60"][0]["v_pre"][60], mapped["v_pre"][60])
    assert torch.equal(conditions["v_pre-layer-60"][0]["v_pre"][62], native["v_pre"][62])
    assert torch.equal(conditions["terminal-suffix"][0]["k"][0][:, :1], native["k"][0][:, :1])
    assert torch.equal(conditions["terminal-suffix"][0]["k"][0][:, 1:], mapped["k"][0][:, 1:])

    expected_slots = {
        "full-content": ("q_pre", "k_pre", "v_pre"),
        "full-dynamics": ("a", "b"),
        "full-delta": ("q_pre", "k_pre", "v_pre", "a", "b"),
        "full-core-content": ("v_pre",),
        "full-core-content-plus-dynamics": ("v_pre", "a", "b"),
    }
    for name, slots in expected_slots.items():
        patched, condition = conditions[name]
        assert condition.patch is not None
        assert condition.patch.name == name
        assert condition.patch.slots == slots
        assert (condition.patch.layer_start, condition.patch.layer_stop) == (0, 63)
        assert (condition.patch.position_start, condition.patch.position_stop) == (0, 3)
        for slot in slots:
            assert torch.equal(patched[slot][60], mapped[slot][60])

    assert torch.equal(conditions["full-content"][0]["a"][60], native["a"][60])
    assert torch.equal(conditions["full-dynamics"][0]["q_pre"][60], native["q_pre"][60])
    assert torch.equal(conditions["full-core-content"][0]["a"][60], native["a"][60])
    assert torch.equal(conditions["full-core-content-plus-dynamics"][0]["q_pre"][60], native["q_pre"][60])
    assert conditions["full-v_pre"][0] is not conditions["full-core-content"][0]
    assert torch.equal(native["v_pre"][60], original)


def test_promoted_conditions_require_live_promoted_layers() -> None:
    native, mapped = _slots(), _slots(100)
    native["v_pre"][62] = None
    mapped["v_pre"][62] = None

    with pytest.raises(ValueError, match="62"):
        promoted_condition_slots(native, mapped, context_len=1, cache_len=3)


class _Tokenizer:
    eos_token_id = None

    def __len__(self) -> int:
        return 4

    def decode(self, ids, *, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(str(int(token_id)) for token_id in ids)


@dataclass
class _Cache:
    bias: float
    calls: list[tuple[int, int]]


class _Receiver:
    input_device = torch.device("cpu")
    tok = _Tokenizer()

    def clone_cache(self, cache: _Cache) -> _Cache:
        return _Cache(cache.bias, list(cache.calls))

    def forward(self, ids, cache, *, position_ids, logits_to_keep):
        del logits_to_keep
        token_id = int(ids[0, -1])
        position = int(position_ids[0, -1])
        cache.calls.append((token_id, position))
        logits = torch.tensor([0.0, 1.0 + cache.bias, 2.0 - cache.bias, -1.0])
        return SimpleNamespace(logits=logits.reshape(1, 1, -1))


def _condition_caches():
    return {
        "native": (_Cache(0.0, []), ConditionSpec("native", "native", None)),
        "mapped": (_Cache(0.5, []), ConditionSpec("mapped", "mapped", None)),
    }


def test_teacher_force_uses_shared_tokens_incrementing_positions_and_full_vocab_metrics() -> None:
    receiver = _Receiver()
    original = _condition_caches()

    rows = teacher_force(
        receiver,
        original,
        torch.tensor([[3]]),
        10,
        [2, 1, 2],
        reference_condition="native",
    )

    by_name = {row.condition.name: row for row in rows}
    native = by_name["native"].steps
    mapped = by_name["mapped"].steps
    assert [step.step for step in native] == [0, 1, 2]
    assert [step.position_id for step in native] == [10, 11, 12]
    assert [step.tokens_forced_before for step in native] == [0, 1, 2]
    assert [step.is_continuation_boundary for step in native] == [True, False, False]
    assert [step.forced_token_id for step in native] == [2, 1, 2]
    assert [step.phase for step in native] == ["first_token", "later_token", "later_token"]
    assert all(step.kl_reference_to_condition == pytest.approx(0.0) for step in native)
    assert all(step.js_divergence == pytest.approx(0.0) for step in native)
    assert all(step.kl_reference_to_condition > 0 for step in mapped)
    assert all(step.js_divergence > 0 for step in mapped)
    assert original["native"][0].calls == []
    assert original["mapped"][0].calls == []


def test_greedy_reference_is_seed_independent_and_starts_at_boundary() -> None:
    receiver = _Receiver()
    cache = _Cache(0.0, [])
    cfg = SamplingConfig(max_new_tokens=3)

    first = generate_reference(receiver, cache, torch.tensor([[3]]), 7, cfg, seed=1)
    second = generate_reference(receiver, cache, torch.tensor([[3]]), 7, cfg, seed=999)

    assert first == second == [2, 2, 2]
    assert cache.calls == []


def test_sampling_config_is_safely_bounded() -> None:
    with pytest.raises(ValueError, match=r"\[1, 256\]"):
        SamplingConfig(max_new_tokens=257)
    with pytest.raises(ValueError, match="at least one seed"):
        SamplingConfig(seeds=())


def test_main_defaults_to_both_greedy_references_and_writes_output(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_run_probe(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {"ok": True})

    monkeypatch.setattr("kvt.analysis.cache_trajectory_probe.run_probe", fake_run_probe)
    output = tmp_path / "nested" / "trajectory.json"

    assert main([
        "--pair", "pair",
        "--map", "map",
        "--item-id", "C002",
        "--output", str(output),
    ]) == 0
    assert captured["reference_conditions"] == ["native", "mapped"]
    assert captured["sampling"] == SamplingConfig()
    assert output.read_text() == '{\n  "ok": true\n}\n'


def test_main_forwards_sample_controls(monkeypatch) -> None:
    captured = {}

    def fake_run_probe(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {})

    monkeypatch.setattr("kvt.analysis.cache_trajectory_probe.run_probe", fake_run_probe)

    assert main([
        "--pair", "pair",
        "--map", "map",
        "--item-id", "C002",
        "--reference-condition", "mapped",
        "--sample",
        "--seed", "7",
        "--seed", "9",
        "--max-new-tokens", "12",
        "--temperature", "0.7",
        "--top-p", "0.9",
        "--sample-top-k", "8",
    ]) == 0
    assert captured["reference_conditions"] == ["mapped"]
    assert captured["sampling"] == SamplingConfig(
        sample=True,
        seeds=(7, 9),
        max_new_tokens=12,
        temperature=0.7,
        top_p=0.9,
        top_k=8,
    )
