import pytest
import torch

from kvt_vllm.inkling_patch_memory import overwrite_global, patch_input


def snapshot(n, fill):
    return {
        "rank": 0,
        "prefix_length": n,
        "signature": [{"window": None}, {"window": 4}],
        "states": [
            {"kv_start": 0, "groups": {s: torch.full((n, 2), fill) for s in ("cached_k", "cached_v", "conv_k")}}
            for _ in range(2)
        ],
    }


def test_native_patch_preserves_positions_local_and_convolution_state():
    ids = list(range(500))
    fragment, offset = patch_input(ids, 12, 320, 400)
    assert fragment == ids[:12] + ids[192:400]
    assert fragment[offset:] == ids[320:400]
    dst, src = snapshot(490, 1), snapshot(len(fragment), 2)
    overwrite_global(dst, src, 320, 400, offset)
    for stream, value in dst["states"][0]["groups"].items():
        wanted = torch.ones_like(value)
        if stream.startswith("cached_"):
            wanted[320:400] = 2
        torch.testing.assert_close(value, wanted)
    assert all((v == 1).all() for v in dst["states"][1]["groups"].values())
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        overwrite_global(dst, src, 320, 399, offset)
