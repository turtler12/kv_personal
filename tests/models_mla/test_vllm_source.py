"""Source prefill on vLLM (CPU): the connector's capture over a multi-step prefill with the blocks held until saved
(and its refusals); :class:`VllmSource` against a fake server that writes what the real connector writes (the HF
tiny GLM-4.7-Flash cache put in vLLM's paged layout, read back by the ``mla`` plugin) yields the HF adapter's slots
exactly, and a mapped GLM-5.3 prefix built through it equals the HF-source build; maps reading uncaptured slots and
servers of another revision are refused."""

from __future__ import annotations

import enum
import json
import sys
import types
from pathlib import Path

import httpx
import pytest
import torch
from mla_helpers import load, tiny

from kvt.config.schema import VllmServer
from kvt.evals.arms import MappedPrefix
from kvt.gen import vllm as V
from kvt.gen.vllm_source import VllmSource, check_map, embedding
from kvt.maps import bridge, tokfeat
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.mla_dsa import MlaDsaAdapter
from kvt.stats.base import SHARED_LAYER
from kvt_vllm import arch, code_digest, tokenizer_sha
from kvt_vllm import layout as L

BS, NB = 4, 64


@pytest.fixture(autouse=True)
def roots(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))


@pytest.fixture(scope="module")
def fx(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("tiny")
    return {n: tiny(n, root) for n in ("glm4_moe_lite", "glm_moe_dsa")}


@pytest.fixture(scope="module")
def flash(fx):  # noqa: ANN001, ANN201
    return load(fx["glm4_moe_lite"])


# ------------------------------------------------------------------------------------------------- the connector
@pytest.fixture
def inject(monkeypatch):  # noqa: ANN001, ANN201
    """``kvt_vllm.inject`` on the installed vLLM, else on a stub of the four base-class names it imports."""
    try:
        import vllm.distributed as vd
        import vllm.distributed.kv_transfer.kv_connector.v1.base  # noqa: F401

        monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 0)
    except ImportError:
        base = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")

        class Role(enum.Enum):
            SCHEDULER = 0
            WORKER = 1

        class Base:
            def __init__(self, vllm_config, role, kv_cache_config) -> None:  # noqa: ANN001
                self._meta = None

            def bind_connector_metadata(self, m) -> None:  # noqa: ANN001
                self._meta = m

            def _get_connector_metadata(self):  # noqa: ANN202
                return self._meta

        base.KVConnectorBase_V1, base.KVConnectorRole = Base, Role
        base.KVConnectorMetadata, base.SupportsHMA = type("KVConnectorMetadata", (), {}), type("SupportsHMA", (), {})
        dist = types.ModuleType("vllm.distributed")
        dist.get_tensor_model_parallel_rank = lambda: 0
        mods = {"vllm": types.ModuleType("vllm"), "vllm.distributed": dist, base.__name__: base}
        for name in ("vllm.distributed.kv_transfer", "vllm.distributed.kv_transfer.kv_connector",
                     "vllm.distributed.kv_transfer.kv_connector.v1"):
            mods[name] = types.ModuleType(name)
        for k, v in mods.items():
            monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.delitem(sys.modules, "kvt_vllm.inject", raising=False)
    import kvt_vllm.inject as mod

    yield mod
    sys.modules.pop("kvt_vllm.inject", None)


def _cfg(hf, *, tp: int = 1, prefix_caching: bool = False):  # noqa: ANN001, ANN202
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                              pipeline_parallel_size=1, tensor_parallel_size=tp),
        cache_config=types.SimpleNamespace(cache_dtype="bfloat16", enable_prefix_caching=prefix_caching),
        model_config=types.SimpleNamespace(hf_config=hf, model="/hub/models--x/snapshots/rev0123456789"),
        kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config={}))


def _mla_cfg(layers: int = 3, latent: int = 8, rope: int = 4):  # noqa: ANN202
    return types.SimpleNamespace(num_hidden_layers=layers, kv_lora_rank=latent, qk_rope_head_dim=rope,
                                 model_type="glm4_moe_lite")


def _groups(n_layers: int):  # noqa: ANN202
    names = [f"model.layers.{i}.self_attn.attn" for i in range(n_layers)]
    return names, types.SimpleNamespace(kv_cache_groups=[types.SimpleNamespace(
        layer_names=names, kv_cache_spec=types.SimpleNamespace(block_size=BS))])


def _step(worker, meta) -> set[str] | None:  # noqa: ANN001
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)
    worker.wait_for_save()
    return worker.get_finished(set())[0]


def test_capture_after_a_multi_step_prefill_holds_blocks_until_saved(inject, tmp_path) -> None:  # noqa: ANN001
    cfg = _mla_cfg()
    names, kcc = _groups(3)
    sched = inject.KvtInjectConnector(_cfg(cfg), inject.KVConnectorRole.SCHEDULER, kcc)
    worker = inject.KvtInjectConnector(_cfg(cfg), inject.KVConnectorRole.WORKER, kcc)
    caches = {n: torch.zeros(NB, BS, 12, dtype=torch.bfloat16) for n in names}
    worker.register_kv_caches(caches)
    T, path = 10, tmp_path / "cap.safetensors"
    req = types.SimpleNamespace(request_id="r0", kv_transfer_params={"kvt_capture": str(path), "kvt_capture_n": T},
                                num_prompt_tokens=T, num_computed_tokens=0)
    assert sched.get_num_new_matched_tokens(req, 0) == (0, False)
    blocks = [9, 3, 30]
    g = torch.Generator().manual_seed(0)
    lat, kpe = torch.randn(3, T, 8, generator=g).bfloat16(), torch.randn(3, T, 4, generator=g).bfloat16()
    for a, e in ((0, 4), (4, 8), (8, 10)):          # chunked prefill: the "forward" writes each step's rows
        for i, n in enumerate(names):
            L.write_mla(L.blocks3d(caches[n], 12), L.slots_for(blocks, BS, a, e), lat[i, a:e], kpe[i, a:e])
        req.num_computed_tokens = e
        assert _step(worker, sched.build_connector_meta(None)) is None
    delay, params = sched.request_finished_all_groups(req, (blocks,))
    assert delay is True and params == {"kvt_capture": str(path)} and not path.exists()
    meta = sched.build_connector_meta(None)
    assert list(meta.captures) == ["r0"]
    assert _step(worker, meta) == {"r0"}            # rows copied: the blocks may be freed
    worker.shutdown()
    f = L.RowsFile(path)
    assert (f.n, f.slots, f.extra["revision"], f.extra["connector"]) == (T, ("latent", "rope_k"), "rev0123456789",
                                                                        code_digest())
    for i in range(3):
        assert torch.equal(f.get("latent", i, 0, T), lat[i])
        assert torch.equal(f.get("rope_k", i, 2, T), L.vllm_to_hf_rope(kpe[i], 4)[2:])   # kvt's HF rope order
    assert not sched.build_connector_meta(None).captures and _step(worker, sched.build_connector_meta(None)) is None


@pytest.mark.parametrize("why", ["tp", "prefix", "short"])
def test_capture_refusals_free_blocks_and_say_why(inject, tmp_path, why) -> None:  # noqa: ANN001
    names, kcc = _groups(3)
    c = _cfg(_mla_cfg(), tp=2 if why == "tp" else 1, prefix_caching=why == "prefix")
    sched = inject.KvtInjectConnector(c, inject.KVConnectorRole.SCHEDULER, kcc)
    req = types.SimpleNamespace(request_id="r1", kv_transfer_params={"kvt_capture": "/x", "kvt_capture_n": 10},
                                num_prompt_tokens=10, num_computed_tokens=6 if why == "short" else 10)
    delay, params = sched.request_finished_all_groups(req, ([1, 2, 3],))
    assert delay is False and {"tp": "TP 2", "prefix": "prefix caching", "short": "6 computed"}[why] in \
        params["kvt_capture_error"]
    assert not sched.build_connector_meta(None).captures


# ------------------------------------------------------------------------------------------------- the source
class FakeSource:
    """vLLM's /v1/completions on the tiny Flash: its HF prefill's cache put in vLLM's paged layout, read back by the
    ``mla`` plugin into the rows file, as the connector writes it after the request."""

    def __init__(self, adapter: MlaDsaAdapter, revision: str) -> None:
        self.a, self.revision, self.bodies = adapter, revision, []
        self.chunk: int | None = None   # the HF prefill chunk standing in for vLLM's forward
        cfg = adapter.model.config
        self.lay = arch.for_model_type(str(cfg.model_type)).cache(cfg, "bfloat16")
        self.names = [f"model.layers.{i}.self_attn.attn" for i in range(adapter.cache.n_layers)]
        self.width = int(cfg.kv_lora_rank) + int(cfg.qk_rope_head_dim)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        body = json.loads(request.content)
        self.bodies.append(body)
        ids, kv = body["prompt"], body["kv_transfer_params"]
        assert body["max_tokens"] == 1 and kv["kvt_capture_n"] == len(ids)
        with torch.no_grad():
            rows = self.a.cache_rows(self.a.prefill(torch.tensor([ids]), chunk=self.chunk).cache, len(ids))
        caches = {n: torch.zeros(-(-len(ids) // BS) + 2, BS, self.width, dtype=torch.bfloat16) for n in self.names}
        self.lay.register(caches, {n: 0 for n in caches})
        blocks = list(range(len(next(iter(caches.values())))))[::-1]
        slots = L.slots_for(blocks, BS, 0, len(ids))
        rope = int(self.a.model.config.qk_rope_head_dim)
        for i, n in enumerate(self.names):
            L.write_mla(L.blocks3d(caches[n], self.width), slots, rows["latent"][i],
                        L.hf_to_vllm_rope(rows["rope_k"][i], rope))
        L.save_rows(kv["kvt_capture"], self.lay.capture(caches, [slots]),
                    extra={"capture": "vllm", "revision": self.revision, "connector": code_digest()})
        return httpx.Response(200, json={"choices": [{"text": "x"}], "kv_transfer_params": {
            "kvt_capture": kv["kvt_capture"]}})


def _served(spec, srv: VllmServer, **over: str) -> None:  # noqa: ANN001
    d = V.run_dir(srv)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"engine": "vllm-0.32.0", "served_model_name": srv.model, "connector": code_digest(),
           "max_model_len": str(srv.max_model_len), "tp": "1", "model_type": "glm4_moe_lite",
           "revision": spec.revision, "tokenizer": tokenizer_sha(spec.tokenizer_id), "pid": "0", **over}
    (d / V.SERVED).write_text(json.dumps(rec))


def _source(flash: MlaDsaAdapter, **over: str) -> tuple[VllmSource, FakeSource]:
    srv = VllmServer(name="flash-srv", model=flash.spec.name, port=1, devices=(0,), gpu_memory_utilization=0.5,
                     max_model_len=4096, inflight=1, shm_gb=1.0, build_chunk=4096, attempts=2)
    _served(flash.spec, srv, **over)
    fake = FakeSource(flash, flash.spec.revision)
    s = VllmSource(srv, flash.spec, client=httpx.Client(transport=httpx.MockTransport(fake)))
    s.sleep = lambda _t: None
    return s, fake


def _equal(a, b) -> None:  # noqa: ANN001
    assert set(a) == set(b)
    for k in a:
        for i, (x, y) in enumerate(zip(a[k], b[k], strict=True)):
            assert (x is None) == (y is None), (k, i)
            if x is not None:
                assert x.dtype == y.dtype and torch.equal(x, y), (k, i)


def test_vllm_source_yields_the_hf_capture(flash, tmp_path) -> None:  # noqa: ANN001
    src, fake = _source(flash)
    assert src.cache == flash.cache and src.kind == flash.kind and src.captured() == ("latent", "rope_k")
    ids = torch.randint(16, 90, (1, 23), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        ref = flash.capture_slots(ids)
        _equal(src.capture_slots(ids), ref)
        for stride, chunk in ((1, 8), (2, 6)):
            got = list(src.capture_chunks(ids, stride=stride, chunk=chunk))
            whole = flash.capture_slots(ids, stride=stride)
            per = chunk // stride
            assert len(got) == -(-int(whole["latent"][0].shape[1]) // per)
            for n, g in enumerate(got):
                _equal(g, {k: [None if x is None else x[:, n * per:(n + 1) * per] for x in v]
                           for k, v in whole.items()})
        _equal(src.to_slots(src.prefill(ids).cache, stride=3), flash.to_slots(flash.prefill(ids).cache, stride=3))
    assert len(fake.bodies) == 4 and not list((V.run_dir(src.server) / "capture").glob("*"))   # files consumed
    assert torch.equal(embedding(flash.spec), tokfeat.table(flash).cpu())
    assert src.provenance() == {"source_engine": "vllm-0.32.0:flash-srv"}


def _pair_map(src, rcv) -> SlotMap:  # noqa: ANN001
    """A non-trivial GLM-4.7-Flash -> GLM-5.3 map reading both MLA slots and the token block."""
    g = torch.Generator().manual_seed(0)
    hidden = int(src.model.config.hidden_size)
    w_in = src.cache.slot("rope_k").width + src.cache.slot("latent").width + 2 * hidden
    layers = []
    for s in rcv.cache.slots:
        for t in s.layers:
            i = min(t, src.cache.n_layers - 1)
            layers.append(SlotLayerMap(target_layer=t, target_slot=s.name, heads=s.heads,
                                       inputs=((i, "rope_k"), (i, "latent"), (SHARED_LAYER, tokfeat.TOK)),
                                       W=0.05 * torch.randn(w_in, s.width, generator=g), x_mean=None, y_mean=None))
    return SlotMap(source=src.spec.identity(), receiver=rcv.spec.identity(), n_target_layers=rcv.cache.n_layers,
                   layers=tuple(layers), meta={})


@pytest.mark.parametrize("chunk", [None, 6])
def test_mapped_prefix_through_vllm_source_equals_the_hf_build(fx, flash, chunk) -> None:  # noqa: ANN001
    full = load(fx["glm_moe_dsa"])
    light = MlaDsaAdapter.layout_only(fx["glm_moe_dsa"].spec)
    sm = _pair_map(flash, light)
    src, fake = _source(flash)
    src.check_map(sm)
    for a in (flash, src):
        tokfeat.enable(a, tokfeat.map_kind(sm))
    ids = [*fx["glm_moe_dsa"].start_ids, *torch.randint(16, 90, (25,), generator=torch.Generator().manual_seed(4))
           .tolist()]
    head = tuple(fx["glm_moe_dsa"].start_ids)
    bridge.save_head_slots(full, head)
    rows = []
    for a in (flash, src):
        p = MappedPrefix(key="k", ids=tuple(ids), source=a, slot_map=sm, map_dtype="fp32", head=head)
        if a is flash:   # the HF build's source ranges, which the fake server's prefill repeats
            fake.chunk = None if chunk is None else p.build_range(light, chunk)
        with torch.inference_mode():
            rows.append(light.cache_rows(p.build(light, chunk), len(ids)))
    _equal(rows[1], rows[0])


def test_map_reading_an_uncaptured_slot_is_refused(fx, flash) -> None:  # noqa: ANN001
    light = MlaDsaAdapter.layout_only(fx["glm_moe_dsa"].spec)
    sm = _pair_map(flash, light)
    m0 = sm.layers[0]
    bad = SlotMap(source=sm.source, receiver=sm.receiver, n_target_layers=sm.n_target_layers, meta={},
                  layers=(SlotLayerMap(target_layer=m0.target_layer, target_slot=m0.target_slot, heads=m0.heads,
                                       inputs=((0, "index"),), W=torch.zeros(4, m0.d_out), x_mean=None, y_mean=None),
                          *sm.layers[1:]))
    with pytest.raises(ValueError, match=r"source slots \['index'\]"):
        check_map(bad, ("latent", "rope_k"), flash.spec)
    with pytest.raises(ValueError, match="does not hold"):
        check_map(bad, (), flash.spec)


@pytest.mark.parametrize("over", [{"revision": "f" * 40}, {"tokenizer": "0" * 16}, {"tp": "2"}, {"connector": "x"}])
def test_a_server_of_another_revision_is_refused(flash, over) -> None:  # noqa: ANN001
    src, _ = _source(flash, **over)
    with pytest.raises(V.ServerMismatch):
        src.connect()


def test_a_capture_error_reply_raises(flash, tmp_path) -> None:  # noqa: ANN001
    src, fake = _source(flash)

    def refuse(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        kv = json.loads(request.content)["kv_transfer_params"]
        return httpx.Response(200, json={"kv_transfer_params": {"kvt_capture": kv["kvt_capture"],
                                                                "kvt_capture_error": "capture needs a TP 1 server"}})

    src.http = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(RuntimeError, match="TP 1"):
        src.capture_slots(torch.tensor([[17, 18, 19]]))
    assert Path(V.run_dir(src.server) / "capture").is_dir()


def test_source_gate_metrics_and_verdict() -> None:
    from kvt_vllm.gates import source_gate as G

    g = torch.Generator().manual_seed(0)
    ref = {"latent": [torch.randn(1, 6, 8, generator=g) for _ in range(3)]}
    near = {"latent": [x + 1e-3 * torch.randn(x.shape, generator=g) for x in ref["latent"]]}
    far = {"latent": [x + 0.2 * torch.randn(x.shape, generator=g) for x in ref["latent"]]}
    base, ok, bad = (G.compare(x, ref, ["latent"]) for x in (near, near, far))
    assert all(r[1] < 1e-2 and r[2] > 0.999 for r in ok["latent"])
    assert G.verdict(ok, base, 2.0) == [] and len(G.verdict(bad, base, 2.0)) == 3
    d = G.logprob_diff({"a": -0.1, "b": -2.0}, {"a": -0.1, "c": -1.0})
    assert d["top1"] == 1.0 and d["overlap"] == 0.5 and d["max_abs"] == 1.0
    reqs = [types.SimpleNamespace(prefix=types.SimpleNamespace(length=n)) for n in (10, 500, 2000, 9000, 300000)]
    assert [r.prefix.length for r in G.pick(reqs, 2, 100, 10000)] == [500, 9000]
