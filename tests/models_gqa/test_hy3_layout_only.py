"""Hy3 as a layout-only GQA receiver (CPU): a weightless tiny Hy3 packs a mapped prefix into the same cache rows as
the full-weight receiver; the hy3-b300 vLLM server entry."""

from __future__ import annotations

import pytest
import torch

from kvt.config.load import load_vllm_servers
from kvt.models.gqa import GqaAdapter, GqaLayout
from kvt.maps import bridge
from tests.models_gqa.conftest import CPU
from tests.models_gqa.test_gqa_layout_only import _build, scaled_map

@pytest.fixture(scope="module")
def hy3(tiny):  # noqa: ANN001, ANN201
    fx = tiny("hy_v3")
    return fx, GqaAdapter.load(fx.spec, CPU)


@pytest.mark.parametrize("chunk", [None, 6])
def test_hy3_layout_only_packs_like_the_full_receiver(hy3, chunk) -> None:  # noqa: ANN001
    fx, full = hy3
    light = GqaAdapter.layout_only(fx.spec)
    assert isinstance(light, GqaLayout) and light.weightless and light.model is None and light.tp is None
    assert light.cache == full.cache and light.dtype == full.dtype == torch.bfloat16
    assert light.capture_bytes() == full.capture_bytes()
    ids = torch.randint(4, 60, (23,), generator=torch.Generator().manual_seed(1)).tolist()
    head = ids[:3]
    sm = scaled_map(full)
    bridge.save_head_slots(full, head)
    ref = full.cache_rows(_build(full, full, sm, ids, head, chunk), len(ids))
    got = light.cache_rows(_build(full, light, sm, ids, head, chunk), len(ids))
    assert ref.keys() == got.keys() == {"k", "v"}
    for name in ref:
        for x, y in zip(ref[name], got[name], strict=True):
            assert x.shape == (2, len(ids), 16) and x.dtype == y.dtype and torch.equal(x, y)
    with pytest.raises(RuntimeError, match="no weights"):
        light.prefill(torch.tensor([ids]))



def test_hy3_server_config() -> None:
    srv = load_vllm_servers()["hy3-b300"]
    assert (srv.model, srv.tp, srv.max_model_len) == ("hy3", 4, 204800)
    assert srv.port != load_vllm_servers()["glm5.3-b300"].port
