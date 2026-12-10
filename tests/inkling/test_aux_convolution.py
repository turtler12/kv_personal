from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_aux_convolution import replace_convolutions


def test_native_convolution_preserves_early_groups_and_native_head():
    tensors = {
        f"target/{rank}/{visit}/{state}": torch.full((3, 2), float(visit))
        for rank in range(2)
        for visit in (11, 17, 23)
        for state in ("conv_attn", "conv_mlp")
    }
    arena = SimpleNamespace(
        config={"length": 14, "target": {"identity": {"world": 2}, "signature": [{"kernel_size": 4}] * 48}},
        tensor=lambda key: tensors[key],
    )
    weights = SimpleNamespace(
        source_visit=11,
        maps={f"{visit}.conv_attn": (torch.eye(2) * 2, torch.ones(2)) for visit in (17, 23)},
    )
    assert replace_convolutions(arena, weights, 12, 17) == 4
    for rank in range(2):
        for visit in (17, 23):
            x = tensors[f"target/{rank}/{visit}/conv_attn"]
            assert torch.equal(x[0], torch.full((2,), float(visit)))
            assert torch.equal(x[1:], torch.full((2, 2), 23.0))
            assert torch.equal(tensors[f"target/{rank}/{visit}/conv_mlp"], torch.full((3, 2), float(visit)))
    assert torch.equal(tensors["target/0/11/conv_attn"], torch.full((3, 2), 11.0))
    with pytest.raises(Exception, match="exact native completed"):
        replace_convolutions(arena, weights, 12, 11)


def test_first_local_anchor_has_every_global_output_convolution():
    from scripts.inkling_aux_conv_fit import target_global_visits

    assert target_global_visits(4) == [5, 11, 17, 23, 29, 35, 41, 47]
    assert target_global_visits(5) == [11, 17, 23, 29, 35, 41, 47]
    assert target_global_visits(11) == [17, 23, 29, 35, 41, 47]
