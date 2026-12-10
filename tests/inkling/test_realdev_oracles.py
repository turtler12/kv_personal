import copy

import pytest
import torch

from scripts.inkling_realdev_oracles import VARIANTS, replace_states, selected

STATES = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")


@pytest.mark.parametrize(
    "variant,count",
    [
        ("native_all", 288),
        ("native_global_k", 8),
        ("native_global_v", 8),
        ("native_global_kv", 16),
        ("native_local_conv", 272),
        ("native_global23", 2),
    ],
)
def test_exact_oracle_group_counts(variant, count):
    assert sum(selected(variant, v, s) for v in range(48) for s in STATES) == count


@pytest.mark.parametrize("variant", VARIANTS)
def test_oracle_swap_preserves_every_other_state_and_source(variant):
    mapped = dict(
        identity=dict(model="Small"),
        prefix_sha256="same",
        snapshot=dict(
            rank=0,
            world=8,
            prefix_length=8,
            signature=[dict(visit=v) for v in range(48)],
            states=[
                dict(kv_start=0, conv_start=5, groups={s: torch.ones(3, 2, dtype=torch.bfloat16) for s in STATES})
                for _ in range(48)
            ],
        ),
    )
    teacher = copy.deepcopy(mapped)
    for row in teacher["snapshot"]["states"]:
        for value in row["groups"].values():
            value.fill_(9)
    out, names = replace_states(mapped, teacher, variant)
    assert len(names) == sum(selected(variant, v, s) for v in range(48) for s in STATES)
    for v, row in enumerate(out["snapshot"]["states"]):
        for s, value in row["groups"].items():
            assert torch.equal(value, torch.full_like(value, 9 if selected(variant, v, s) else 1))
            assert (mapped["snapshot"]["states"][v]["groups"][s] == 1).all()
    teacher["prefix_sha256"] = "different"
    with pytest.raises(AssertionError):
        replace_states(mapped, teacher, variant)
