from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_grid_inplace import load_features, next_budget, patch_pages, publish_features
from kvt_vllm.inkling_grid_memory import apply_weights


def test_exact_cut_and_unchanged_decode_budget():
    assert [next_budget(i, 2051, 2048) for i in (0, 2048, 2051, 2070)] == [2048, 3, 2048, 2048]
    with pytest.raises(ValueError):
        next_budget(0, 0, 1)


def test_only_owned_global_pages_change_and_match_reference():
    n, h = 7, 2
    generator = torch.Generator().manual_seed(29)
    pages = [torch.randn(9, 1, 4, 256, generator=generator).bfloat16() for _ in range(8)]
    visits = [
        SimpleNamespace(window=None, logical_visit=5 + 6 * b, attention_name=str(b), head_dim=128, kv=t)
        for b, t in enumerate(pages)
    ]
    local = torch.randn(5)
    visits.append(SimpleNamespace(window=1024, kv=local))
    local_before = local.clone()
    block = torch.tensor([2, 2, 2, 2, 6, 6, 6])
    offset = torch.tensor([0, 1, 2, 3, 0, 1, 2])

    class Bridge:
        world = 8

        def request_slots(self):
            return lambda *args: (block, offset)

    bridge = Bridge()
    bridge.visits = visits
    tables = {str(k): None for k in range(8)}
    W = [torch.randn(8, 385, 128, generator=generator) * 0.02 for _ in range(2)]
    phi = torch.randn(n, 128, generator=generator)
    expected = []
    for k, t in enumerate(pages):
        v = t.clone()
        raw = t[block, :, offset, :].reshape(n, 2, 128)
        actual = apply_weights(phi, raw, h, W[0][k], W[1][k])
        v[block, :, offset, :] = actual.reshape(-1, 1, 256)
        expected.append(v)
    assert patch_pages(bridge, tables, phi, h, W, "cpu") == 8
    assert all(torch.equal(t, v) for t, v in zip(pages, expected, strict=True)) and torch.equal(local, local_before)


def test_nonce_bound_handoff_fails_on_wrong_prompt(tmp_path):
    p = dict(
        nonce="id",
        prefix_sha256="small",
        source_prefix_sha256="original",
        head=2,
        prefix=8,
        weight_index_sha256="weights",
    )
    phi = torch.rand(8, 128)
    publish_features(tmp_path, p, phi)
    assert torch.equal(phi, load_features(tmp_path, p))
    with pytest.raises(ValueError):
        load_features(tmp_path, dict(p, source_prefix_sha256="other"))
