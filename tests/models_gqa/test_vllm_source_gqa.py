"""Source prefill on vLLM for a GQA source (CPU): a fake server puts the tiny Qwen3's HF cache in vLLM's paged layout
and the ``gqa`` plugin captures it; :class:`VllmSource` then yields the HF adapter's slots exactly, and a mapped
prefix built through it equals the HF-source build. A TP-sharded capture is refused."""

from __future__ import annotations

import json

import httpx
import pytest
import torch

from kvt.config.schema import VllmServer
from kvt.evals.arms import MappedPrefix
from kvt.gen import vllm as V
from kvt.gen.vllm_source import VllmSource
from kvt.maps import bridge
from kvt.models.gqa import GqaAdapter
from kvt_vllm import arch, code_digest, tokenizer_sha
from kvt_vllm import layout as L
from tests.models_gqa.conftest import CPU
from tests.models_gqa.test_gqa_layout_only import scaled_map

BS = 4


@pytest.fixture(autouse=True)
def run_root(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))


@pytest.fixture(scope="module")
def qwen3(tiny):  # noqa: ANN001, ANN201
    fx = tiny("qwen3")
    return fx, GqaAdapter.load(fx.spec, CPU)


class FakeSource:
    """vLLM's /v1/completions on the tiny Qwen3: its HF prefill's cache rows in vLLM's per-layer
    [blocks, kv heads, block size, K | V] caches, captured by the ``gqa`` plugin into the rows file."""

    def __init__(self, adapter: GqaAdapter) -> None:
        self.a, self.bodies = adapter, []
        self.chunk: int | None = None   # the HF prefill chunk standing in for vLLM's forward
        cfg = adapter.model.config
        self.lay = arch.for_model_type(str(cfg.model_type)).cache(cfg, "bfloat16")
        self.names = [f"model.layers.{i}.self_attn.attn" for i in range(adapter.cache.n_layers)]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        body = json.loads(request.content)
        self.bodies.append(body)
        ids, kv = body["prompt"], body["kv_transfer_params"]
        with torch.no_grad():
            rows = self.a.cache_rows(self.a.prefill(torch.tensor([ids]), chunk=self.chunk).cache, len(ids))   # [heads, T, hd]
        h, d = rows["k"][0].shape[0], rows["k"][0].shape[2]
        nb = -(-len(ids) // BS) + 2
        caches = {n: torch.zeros(nb, h, BS, 2 * d, dtype=torch.bfloat16) for n in self.names}
        self.lay.register(caches, {n: 0 for n in caches})
        slots = L.slots_for(list(range(nb))[::-1], BS, 0, len(ids))
        for i, n in enumerate(self.names):
            caches[n][slots // BS, :, slots % BS] = torch.cat([rows["k"][i], rows["v"][i]], -1).transpose(0, 1)
        L.save_rows(kv["kvt_capture"], self.lay.capture(caches, [slots]),
                    extra={"capture": "vllm", "revision": self.a.spec.revision, "connector": code_digest()})
        return httpx.Response(200, json={"choices": [{"text": "x"}], "kv_transfer_params": {
            "kvt_capture": kv["kvt_capture"]}})


def _source(a: GqaAdapter) -> tuple[VllmSource, FakeSource]:
    srv = VllmServer(name="qwen3-srv", model=a.spec.name, port=1, devices=(0,), gpu_memory_utilization=0.5,
                     max_model_len=4096, inflight=1, shm_gb=1.0, build_chunk=4096, attempts=2)
    d = V.run_dir(srv)
    d.mkdir(parents=True, exist_ok=True)
    (d / V.SERVED).write_text(json.dumps({
        "engine": "vllm-0.32.0", "served_model_name": srv.model, "connector": code_digest(), "tp": "1",
        "max_model_len": str(srv.max_model_len), "model_type": "qwen3", "revision": a.spec.revision,
        "tokenizer": tokenizer_sha(a.spec.tokenizer_id), "pid": "0"}))
    fake = FakeSource(a)
    s = VllmSource(srv, a.spec, client=httpx.Client(transport=httpx.MockTransport(fake)))
    s.sleep = lambda _t: None
    return s, fake


def _equal(a, b) -> None:  # noqa: ANN001
    assert set(a) == set(b)
    for k in a:
        for i, (x, y) in enumerate(zip(a[k], b[k], strict=True)):
            assert (x is None) == (y is None), (k, i)
            if x is not None:
                assert x.dtype == y.dtype and torch.equal(x, y), (k, i)


def test_vllm_source_yields_the_hf_capture(qwen3) -> None:  # noqa: ANN001
    _fx, a = qwen3
    src, fake = _source(a)
    assert src.cache == a.cache and src.kind == "gqa" and src.captured() == ("k", "v")
    ids = torch.randint(4, 60, (1, 23), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        _equal(src.capture_slots(ids), a.capture_slots(ids))
        _equal(src.to_slots(src.prefill(ids).cache, stride=3), a.to_slots(a.prefill(ids).cache, stride=3))
    assert len(fake.bodies) == 2


@pytest.mark.parametrize("chunk", [None, 6])
def test_mapped_prefix_through_vllm_source_equals_the_hf_build(qwen3, chunk) -> None:  # noqa: ANN001
    fx, a = qwen3
    light = GqaAdapter.layout_only(fx.spec)
    sm = scaled_map(a)
    src, fake = _source(a)
    src.check_map(sm)
    ids = [*fx.start_ids, *torch.randint(4, 60, (25,), generator=torch.Generator().manual_seed(4)).tolist()]
    head = tuple(fx.start_ids)
    if head:
        bridge.save_head_slots(a, head)
    rows = []
    for s in (a, src):
        p = MappedPrefix(key="k", ids=tuple(ids), source=s, slot_map=sm, map_dtype="fp32", head=head)
        fake.chunk = None if chunk is None else p.build_range(light, chunk)   # the HF build's source ranges
        with torch.inference_mode():
            rows.append(light.cache_rows(p.build(light, chunk), len(ids)))
    if chunk is None:
        _equal(rows[1], rows[0])
    else:   # a chunked HF build re-rounds its source pieces in bf16: equal up to rounding
        for k in rows[0]:
            for x, y in zip(rows[1][k], rows[0][k], strict=True):
                assert torch.allclose(x.float(), y.float(), rtol=2 ** -6, atol=2 ** -6), k


def test_a_sharded_capture_is_refused(qwen3, monkeypatch) -> None:  # noqa: ANN001
    _fx, a = qwen3
    cfg = a.model.config
    lay = arch.for_model_type("qwen3").cache(cfg, "bfloat16")
    monkeypatch.setattr("kvt_vllm.gqa.tp_rank_world", lambda: (0, 2))
    caches = {f"model.layers.{i}.self_attn.attn": torch.zeros(3, 1, BS, 32, dtype=torch.bfloat16) for i in range(3)}
    lay.register(caches, {n: 0 for n in caches})
    with pytest.raises(ValueError, match="TP 2"):
        lay.capture(caches, [torch.arange(4)])


def test_a_key_normed_after_rope_is_unscaled_before_its_strip(qwen3, monkeypatch) -> None:  # noqa: ANN001
    from dataclasses import replace

    from kvt.models import gqa

    _fx, a = qwen3
    cfg = a.model.config
    assert GqaAdapter.row_scales(a.spec, cfg, lambda k: torch.ones(16)) == {}
    monkeypatch.setitem(gqa.FAMILIES, "qwen3", replace(gqa.FAMILIES["qwen3"], norm_after_rope=True))
    w = torch.linspace(0.5, 2.0, 16)
    w[1] = 0.0                                   # RoPE pair (1, 9) has no position-free content
    got = GqaAdapter.row_scales(a.spec, cfg, lambda k: w)["k"]
    want = 1.0 / w
    want[[1, 9]] = 0.0
    assert len(got) == 3 and all(torch.equal(g, want) for g in got)
    src, _ = _source(a)
    src._scales = {"k": got}
    ids = torch.randint(4, 60, (1, 11), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        plain = a.cache_rows(a.prefill(ids).cache, 11)["k"][0]            # [heads, T, hd] as cached
        k = src.capture_slots(ids)["k"][0]
    pos = torch.arange(11)
    ref = src._codecs["k"].strip(plain.float() * want, pos).to(plain.dtype).transpose(0, 1).reshape(1, 11, -1)
    assert torch.equal(k, ref)
