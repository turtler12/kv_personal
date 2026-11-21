from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from kvt.analysis.c002_probe import (
    LayerSwap,
    SamplingConfig,
    interpolate_slots,
    run_probe,
    run_probe_ids,
    seeded_generation,
    swap_layer_range,
)


class _Tokenizer:
    eos_token_id = None

    def __call__(self, text: str, **_kwargs: object) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[int(x) for x in text.split()]])}

    def decode(self, ids: list[int], **_kwargs: object) -> str:
        return " ".join(map(str, ids))

    def __len__(self) -> int:
        return 8


class _Adapter:
    def __init__(self, offset: float) -> None:
        self.offset = offset
        self.dtype = torch.float32
        self.input_device = torch.device("cpu")
        self.tok = _Tokenizer()
        self.prefill_ids: list[list[int]] = []
        self.cache = SimpleNamespace(slots=(
            SimpleNamespace(name="k", mapped=True, rope=None),
            SimpleNamespace(name="v", mapped=True, rope=None),
        ))

    def _slots(self, ids: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        base = ids.float().unsqueeze(-1) + self.offset
        return {
            "k": [base.clone(), base.clone() + 1],
            "v": [base.clone() + 2, base.clone() + 3],
        }

    def prefill(self, ids: torch.Tensor, **_kwargs: object) -> SimpleNamespace:
        self.prefill_ids.append([int(x) for x in ids[0]])
        return SimpleNamespace(cache=self._slots(ids))

    def to_slots(self, cache: dict[str, list[torch.Tensor]], **_kwargs: object):
        return cache

    def from_slots(self, slots, **_kwargs: object):
        return {name: [None if x is None else x.clone() for x in per] for name, per in slots.items()}

    def clone_cache(self, cache, n: int = 1):
        assert n == 1
        return copy.deepcopy(cache)

    def forward(self, ids: torch.Tensor, cache, **_kwargs: object) -> SimpleNamespace:
        state = sum(float(x.sum()) for per in cache.values() for x in per if x is not None)
        token = float(ids[0, -1])
        logits = torch.arange(8, dtype=torch.float32) * (1.0 + state / 100.0) + token / 10.0
        for per in cache.values():
            for layer, value in enumerate(per):
                if value is not None:
                    per[layer] = torch.cat((value, ids.float().unsqueeze(-1) + self.offset), dim=1)
        return SimpleNamespace(logits=logits[None, None], cache=cache)


class _AdapterWithNativeOnlySlot(_Adapter):
    def __init__(self, offset: float) -> None:
        super().__init__(offset)
        self.cache = SimpleNamespace(
            slots=(
                SimpleNamespace(name="k", mapped=True, rope=None),
                SimpleNamespace(name="v", mapped=True, rope=None),
                SimpleNamespace(name="h", mapped=False, rope=None),
            ),
            mapped_slots=(
                SimpleNamespace(name="k", mapped=True, rope=None),
                SimpleNamespace(name="v", mapped=True, rope=None),
            ),
        )

    def _slots(self, ids: torch.Tensor) -> dict[str, list[torch.Tensor | None]]:
        out = super()._slots(ids)
        out["h"] = [ids.float().unsqueeze(-1), ids.float().unsqueeze(-1)] if self.offset == 0 else [None, None]
        return out


class _AdapterWithPaddedLogits(_Adapter):
    def forward(self, ids: torch.Tensor, cache, **kwargs: object) -> SimpleNamespace:
        out = super().forward(ids, cache, **kwargs)
        out.logits = torch.cat((out.logits, torch.full((1, 1, 2), -100.0)), dim=-1)
        return out


class _StatefulAdapter(_Adapter):
    def forward(self, ids: torch.Tensor, cache, **_kwargs: object) -> SimpleNamespace:
        state = int(sum(float(x.sum()) for per in cache.values() for x in per if x is not None))
        logits = torch.full((8,), -100.0)
        logits[state % 7] = 100.0
        for per in cache.values():
            for layer, value in enumerate(per):
                if value is not None:
                    per[layer] = torch.cat((value, ids.float().unsqueeze(-1) + self.offset), dim=1)
        return SimpleNamespace(logits=logits[None, None], cache=cache)


def _slots(a: float, b: float):
    return {
        "k": [torch.tensor([[[a]]], dtype=torch.float32), torch.tensor([[[b]]], dtype=torch.float32)],
        "v": [torch.tensor([[[a + 2]]], dtype=torch.float32), torch.tensor([[[b + 2]]], dtype=torch.float32)],
    }


def test_interpolate_and_swap_slots_are_layer_exact() -> None:
    native, mapped = _slots(0, 1), _slots(10, 20)

    mixed = interpolate_slots(native, mapped, 0.25)
    assert mixed["k"][0].item() == pytest.approx(2.5)
    assert mixed["k"][1].item() == pytest.approx(5.75)

    swapped = swap_layer_range(native, mapped, 1, 2)
    assert swapped["k"][0].item() == 0
    assert swapped["k"][1].item() == 20
    assert swapped["v"][1].item() == 22


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_interpolation_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        interpolate_slots(_slots(0, 1), _slots(10, 20), alpha)


def test_probe_reports_exact_topk_interventions_and_five_seeded_generations() -> None:
    source, receiver = _Adapter(offset=10), _Adapter(offset=0)

    result = run_probe(
        source,
        receiver,
        lambda slots: slots,
        "1 2 3",
        map_dtype=None,
        alphas=(0.0, 0.5, 1.0),
        swaps=(LayerSwap(0, 1), LayerSwap(1, 2, base="mapped")),
        top_k=3,
        sampling=SamplingConfig(seeds=(11, 12, 13, 14, 15), max_new_tokens=3, top_k=4),
    )

    assert result.prompt_token_ids == [1, 2, 3]
    assert result.context_len == 2
    assert [c.name for c in result.conditions] == [
        "native",
        "mapped",
        "interpolate:alpha=0",
        "interpolate:alpha=0.5",
        "interpolate:alpha=1",
        "swap:base=native,mapped_layers=[0,1)",
        "swap:base=mapped,native_layers=[1,2)",
    ]
    assert result.conditions[0].top_k.token_ids == [7, 6, 5]
    assert result.conditions[0].top_k.token_texts == ["7", "6", "5"]
    assert result.conditions[0].top_k.logits != result.conditions[1].top_k.logits
    assert result.conditions[0].top_k == result.conditions[2].top_k
    assert result.conditions[1].top_k == result.conditions[4].top_k
    assert all([g.seed for g in c.generations] == [11, 12, 13, 14, 15] for c in result.conditions)
    assert all(len(g.token_ids) == 3 for c in result.conditions for g in c.generations)
    assert result.to_dict()["sampling"]["seeds"] == (11, 12, 13, 14, 15)


def test_sampling_requires_exactly_five_seeds() -> None:
    with pytest.raises(ValueError, match="exactly five"):
        SamplingConfig(seeds=(1, 2))


def test_exact_replay_maps_context_then_prefills_suffix_before_interventions() -> None:
    source, receiver = _Adapter(offset=10), _Adapter(offset=0)

    result = run_probe_ids(
        source,
        receiver,
        lambda slots: slots,
        (1, 2, 3, 4, 5),
        2,
        prompt="exact rendered prompt",
        map_dtype=None,
        alphas=(0.0, 1.0),
        swaps=(LayerSwap(0, 2), LayerSwap(0, 2, base="mapped")),
        sampling=SamplingConfig(max_new_tokens=1),
    )

    assert source.prefill_ids == [[1, 2]]
    assert receiver.prefill_ids == [[1, 2, 3, 4]]
    assert result.context_len == 2
    assert result.prompt_token_ids == [1, 2, 3, 4, 5]
    assert result.conditions[0].top_k == result.conditions[2].top_k
    assert result.conditions[1].top_k == result.conditions[3].top_k
    assert result.conditions[1].top_k == result.conditions[4].top_k
    assert result.conditions[0].top_k == result.conditions[5].top_k


def test_probe_ignores_native_only_slot_presence_mismatch() -> None:
    source, receiver = _Adapter(offset=10), _AdapterWithNativeOnlySlot(offset=0)

    result = run_probe(
        source,
        receiver,
        lambda slots: {**slots, "h": [None, None]},
        "1 2 3",
        map_dtype=None,
        alphas=(0.5,),
        swaps=(LayerSwap(0, 1),),
        sampling=SamplingConfig(max_new_tokens=1),
    )

    assert [condition.name for condition in result.conditions][-2:] == [
        "interpolate:alpha=0.5",
        "swap:base=native,mapped_layers=[0,1)",
    ]


def test_layer_swap_rejects_unknown_base() -> None:
    with pytest.raises(ValueError, match="base"):
        LayerSwap(0, 1, base="other")  # type: ignore[arg-type]


def test_presence_penalty_counts_generated_tokens_not_prompt_tokens() -> None:
    receiver = _Adapter(offset=0)
    cache = receiver.prefill(torch.tensor([[1, 2]])).cache
    plain = seeded_generation(receiver, cache, torch.tensor([[3]]), 2, 0,
                              SamplingConfig(max_new_tokens=3, top_k=1, presence_penalty=0.0))
    penalized = seeded_generation(receiver, cache, torch.tensor([[3]]), 2, 0,
                                  SamplingConfig(max_new_tokens=3, top_k=1, presence_penalty=2.0))

    assert plain.token_ids[0] == penalized.token_ids[0]
    assert plain.token_ids != penalized.token_ids


def test_presence_penalty_supports_padded_model_vocabulary() -> None:
    receiver = _AdapterWithPaddedLogits(offset=0)
    cache = receiver.prefill(torch.tensor([[1, 2]])).cache

    result = seeded_generation(receiver, cache, torch.tensor([[3]]), 2, 0,
                               SamplingConfig(max_new_tokens=2, top_k=1, presence_penalty=1.5))

    assert len(result.token_ids) == 2


def test_forced_first_token_then_continues_from_each_conditions_own_cache() -> None:
    receiver = _StatefulAdapter(offset=0)
    cfg = SamplingConfig(max_new_tokens=3, top_k=1)
    native = receiver.prefill(torch.tensor([[1, 2]])).cache
    mapped = receiver.prefill(torch.tensor([[4, 5]])).cache

    native_result = seeded_generation(
        receiver, native, torch.tensor([[3]]), 2, 0, cfg, forced_first_token_id=6,
    )
    mapped_result = seeded_generation(
        receiver, mapped, torch.tensor([[3]]), 2, 0, cfg, forced_first_token_id=6,
    )

    assert native_result.token_ids[0] == mapped_result.token_ids[0] == 6
    assert native_result.token_ids[1:] != mapped_result.token_ids[1:]


def test_forced_first_token_rejects_out_of_vocabulary_id() -> None:
    receiver = _Adapter(offset=0)
    cache = receiver.prefill(torch.tensor([[1, 2]])).cache

    with pytest.raises(ValueError, match="forced first token id"):
        seeded_generation(
            receiver, cache, torch.tensor([[3]]), 2, 0, SamplingConfig(max_new_tokens=1),
            forced_first_token_id=8,
        )
