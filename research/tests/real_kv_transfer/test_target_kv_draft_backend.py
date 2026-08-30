from __future__ import annotations

import pytest
import torch

from router.research.real_kv_transfer.target_kv_draft_backend import (
    score_candidate_tokens,
    update_target_kv_mirror,
)


class IdentityRope:
    def strip_keys(self, keys, positions, layer_index):
        assert keys.shape[2] == len(positions)
        return keys


def cache(length: int):
    return tuple(
        (
            torch.full((1, 2, length, 4), float(layer)),
            torch.full((1, 2, length, 4), float(layer + 10)),
        )
        for layer in range(4)
    )


def test_target_kv_mirror_appends_only_new_positions_and_crops() -> None:
    first = update_target_kv_mirror(
        cache(3),
        selected_layers=(1, 3),
        rope=IdentityRope(),
        existing=None,
        torch=torch,
        device="cpu",
        dtype=torch.float32,
    )
    assert first.shape == (1, 2, 2, 2, 3, 4)
    assert torch.all(first[:, 0, 0] == 1)
    assert torch.all(first[:, 1, 1] == 13)

    grown = update_target_kv_mirror(
        cache(5),
        selected_layers=(1, 3),
        rope=IdentityRope(),
        existing=first,
        torch=torch,
        device="cpu",
        dtype=torch.float32,
    )
    assert grown.shape[4] == 5
    assert torch.equal(grown[:, :, :, :, :3], first)

    cropped = update_target_kv_mirror(
        cache(2),
        selected_layers=(1, 3),
        rope=IdentityRope(),
        existing=grown,
        torch=torch,
        device="cpu",
        dtype=torch.float32,
    )
    assert cropped.shape[4] == 2
    assert torch.equal(cropped, first[:, :, :, :, :2])


def test_target_kv_mirror_transfers_only_latest_window() -> None:
    mirrored = update_target_kv_mirror(
        cache(5),
        selected_layers=(1, 3),
        rope=IdentityRope(),
        existing=None,
        torch=torch,
        device="cpu",
        dtype=torch.float32,
        window=2,
    )
    assert mirrored.shape == (1, 2, 2, 2, 2, 4)
    assert torch.all(mirrored[:, 0, 0] == 1)
    assert torch.all(mirrored[:, 1, 1] == 13)

    with pytest.raises(ValueError, match="window"):
        update_target_kv_mirror(
            cache(5),
            selected_layers=(1,),
            rope=IdentityRope(),
            existing=None,
            torch=torch,
            device="cpu",
            dtype=torch.float32,
            window=0,
        )


def test_candidate_scoring_matches_full_linear_head() -> None:
    torch.manual_seed(4)
    head = torch.nn.Linear(6, 11, bias=True)
    hidden = torch.randn(1, 1, 6)
    token_ids = torch.tensor([1, 4, 9])
    selected = score_candidate_tokens(head, hidden, token_ids)
    full = head(hidden)[:, -1, :].index_select(1, token_ids)
    assert torch.allclose(selected, full)
