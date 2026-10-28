"""Layout-only Gemma-4 receivers and the ``gemma4`` vLLM cache plugin (CPU), tiny 31b of ``test_gemma4`` (W = 8, k_eq_v)
+ e2b ``gemma4_kv`` source + random map: weightless rows == full-weight rows (whole / chunked, inside / beyond the
window, native head); the plugin fills two vLLM cache groups (sliding: null blocks before the window, own block size;
TP 1 / 2) exactly, writes nothing else, dumps back; through ``VllmGenerator`` the rows a vLLM decode reads continue
exactly like kvt's mapped cache."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
import torch

from kvt.config.schema import VllmServer
from kvt.evals.arms import MappedPrefix
from kvt.gen import vllm as V
from kvt.gen.base import GenRequest
from kvt.maps import bridge
from kvt.models.base import Placement
from kvt.models.gemma4 import Gemma4Adapter, Gemma4KvAdapter, Gemma4Layout, _layer_classes, load_text_model
from kvt_vllm import arch, code_digest
from kvt_vllm import gemma4 as G
from kvt_vllm import layout as L
from tests.models_gemma4.test_gemma4 import W, _ids, _model, _random_e2b_31b_map, _spec, tiny_kv_adapter

HEAD = (2, 5, 6)
LENGTHS = (5, W + 15)               # inside / beyond the sliding window
BS_SW, BS_G, NB = 4, 8, 24          # sliding / full group block sizes (as vLLM's hybrid allocator may pick), blocks
NULL = 0                            # vLLM's null block id


@pytest.fixture(scope="module")
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots_gemma4_vllm")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def pair(roots: Path):  # noqa: ANN201
    """(e2b source, full-weight bf16 31b receiver loaded from its checkpoint, the map)."""
    root = roots / "models"
    spec = _spec(root, "31b")
    _model("31b").save_pretrained(str(root / "31b"))
    model, dmap = load_text_model(spec, Placement(devices=("cpu",)), dtype=torch.float32)
    full = Gemma4Adapter.from_model(spec, model, dmap, Placement(devices=("cpu",)))   # RoPE self-check in fp32
    full.model.to(torch.bfloat16)                     # then the receiver as served: bf16 (weights bf16-exact) ...
    rot = full.model.model.rotary_emb
    full.model.model.rotary_emb = type(rot)(config=full.model.config)   # ... with fp32 RoPE buffers, as loaded
    full.dtype = torch.bfloat16
    src = tiny_kv_adapter(root / "kv")
    return src, full, _random_e2b_31b_map(src, full)


def _prompt(p: int, seed: int = 3) -> tuple[int, ...]:
    return tuple(int(x) for x in torch.cat([torch.tensor(HEAD), _ids(p - len(HEAD), seed)]))


def _rows(receiver, src, sm, ids, chunk):  # noqa: ANN001, ANN202
    p = MappedPrefix(key="k", ids=ids, source=src, slot_map=sm, map_dtype="fp32", head=HEAD)
    with torch.inference_mode():
        return receiver.cache_rows(p.build(receiver, chunk), len(ids))


def _equal(a, b) -> None:  # noqa: ANN001
    assert a.keys() == b.keys()
    for k in a:
        for i, (x, y) in enumerate(zip(a[k], b[k], strict=True)):
            assert (x is None) == (y is None), (k, i)
            if x is not None:
                assert x.dtype == y.dtype == torch.bfloat16 and torch.equal(x, y), (k, i)


@pytest.mark.parametrize("p", LENGTHS)
@pytest.mark.parametrize("chunk", [None, 6])
def test_layout_only_packs_like_the_full_receiver(pair, p: int, chunk) -> None:  # noqa: ANN001
    src, full, sm = pair
    light = Gemma4Adapter.layout_only(full.spec)
    assert isinstance(light, Gemma4Layout) and light.weightless and light.model is None and light.tp is None
    assert light.cache == full.cache and light.dtype == full.dtype == torch.bfloat16 and light.kind == "gemma4"
    assert light.capture_bytes() == full.capture_bytes()
    assert sorted(light._k_norm) == list(full.lay.full)
    bridge.save_head_slots(full, HEAD)
    ids = _prompt(p)
    ref, got = _rows(full, src, sm, ids, chunk), _rows(light, src, sm, ids, chunk)
    _equal(ref, got)
    for i in full.lay.own:
        rows = min(p, W - 1) if full.lay.is_sliding(i) else p
        assert ref["k"][i].shape[1] == rows, i
    with pytest.raises(RuntimeError, match="no weights"):
        light.prefill(torch.tensor([ids]))


def test_cache_rows_of_a_native_prefill_keep_the_sliding_tail(pair) -> None:  # noqa: ANN001
    _src, full, _sm = pair
    ids = torch.tensor([_prompt(20)])
    with torch.no_grad():
        cache = full.prefill(ids).cache                    # sliding layers keep every position here
    rows = full.cache_rows(cache, 20)
    for i in full.lay.own:
        lo = 20 - (W - 1) if full.lay.is_sliding(i) else 0
        assert torch.equal(rows["k"][i], cache.layers[i].keys[0, :, lo:20]), i
        assert torch.equal(rows["v"][i], cache.layers[i].values[0, :, lo:20]), i


def test_layout_only_refusals(pair, roots: Path) -> None:  # noqa: ANN001
    _src, full, _sm = pair
    with pytest.raises(ValueError, match="source kind"):
        Gemma4KvAdapter.layout_only(full.spec)
    bare = roots / "bare"
    bare.mkdir(exist_ok=True)
    for f in Path(full.spec.hf_id).iterdir():
        if not f.name.endswith(".safetensors"):
            shutil.copy(f, bare / f.name)
    from dataclasses import replace

    with pytest.raises(FileNotFoundError, match="k_norm"):
        Gemma4Adapter.layout_only(replace(full.spec, hf_id=str(bare)))


# ------------------------------------------------------------------------------------------------- vLLM side
class Paged:
    """One TP rank's vLLM caches of the tiny 31b: per layer [blocks, local kv heads, block size, K | V], sliding layers
    in cache group 0 (block size ``BS_SW``), full layers in group 1 (``BS_G``); unwritten slots hold a sentinel."""

    SENTINEL = 7.0

    def __init__(self, full: Gemma4Adapter, world: int = 1) -> None:
        self.lay = full.lay
        self.names = [f"language_model.model.layers.{i}.self_attn.attn" for i in self.lay.own]
        self.group = {n: 0 if self.lay.is_sliding(i) else 1 for i, n in zip(self.lay.own, self.names, strict=True)}
        self.caches = {}
        for i, n in zip(self.lay.own, self.names, strict=True):
            h, d = (self.lay.kv_sw, self.lay.hd_sw) if self.lay.is_sliding(i) else (self.lay.kv_g, self.lay.hd_g)
            bs = BS_SW if self.lay.is_sliding(i) else BS_G
            self.caches[n] = torch.full((NB, max(1, h // world), bs, 2 * d), self.SENTINEL, dtype=torch.bfloat16)

    def blocks(self, n_ctx: int, prompt: int) -> tuple[list[int], list[int]]:
        """A request's block ids per group as vLLM allocates them: the sliding group's blocks wholly before the
        window (``get_num_skipped_tokens``) are the null block; both lists cover the whole prompt."""
        skipped = max(0, n_ctx - W + 1) // BS_SW
        sw = [NULL] * skipped + list(range(NB - 1, NB - 1 - (-(-prompt // BS_SW) - skipped), -1))
        g = list(range(1, 1 + -(-prompt // BS_G)))
        return sw, g

    def slots(self, blocks: tuple[list[int], list[int]], start: int, end: int) -> list[torch.Tensor]:
        return [L.slots_for(blocks[0], BS_SW, start, end), L.slots_for(blocks[1], BS_G, start, end)]

    def read(self, blocks: tuple[list[int], list[int]], n: int) -> dict[str, list]:
        """What a vLLM decode at position n reads: a sliding layer's last W - 1 positions, a full layer's all."""
        out: dict[str, list] = {"k": [None] * self.lay.n_layers, "v": [None] * self.lay.n_layers}
        for i, name in zip(self.lay.own, self.names, strict=True):
            kv = self.caches[name]
            lo = max(0, n - (W - 1)) if self.lay.is_sliding(i) else 0
            s = self.slots(blocks, lo, n)[self.group[name]]
            rows = kv[s // kv.shape[2], :, s % kv.shape[2]].transpose(0, 1)
            d = kv.shape[3] // 2
            out["k"][i], out["v"][i] = rows[..., :d], rows[..., d:]
        return out


def _cfg(full: Gemma4Adapter):  # noqa: ANN202
    from kvt.models import registry

    return registry.hf_config(full.spec)


@pytest.mark.parametrize("p", LENGTHS)
def test_plugin_fills_and_dumps_both_cache_groups(pair, tmp_path, monkeypatch, p: int) -> None:  # noqa: ANN001
    src, full, sm = pair
    plug = arch.for_kind("gemma4")
    assert plug.name == "gemma4" and arch.for_model_type("gemma4").name == arch.for_model_type("gemma4_text").name
    rows = _rows(full, src, sm, _prompt(p), None)
    path = tmp_path / "f.safetensors"
    assert plug.save(path, rows, extra={"prefix": "k"}) == path.stat().st_size
    light = Gemma4Adapter.layout_only(full.spec)
    assert plug.file_bytes(full, p) == plug.file_bytes(light, p) == tensor_bytes(path)
    meta = G.Gemma4File(path).meta
    assert meta.n_ctx == p and all(meta.first[i] == (max(0, p - W + 1) if full.lay.is_sliding(i) else 0)
                                   for i in full.lay.own)
    with pytest.raises(ValueError, match="bf16"):
        plug.cache(_cfg(full), "fp8")
    prompt = p + 3
    dumped = []
    for rank in (0, 1):   # TP 2: sliding 2 of 4 kv heads, full 1 of 2 per rank
        monkeypatch.setattr(G, "tp_rank_world", lambda r=rank: (r, 2))
        paged = Paged(full, world=2)
        lay = plug.cache(_cfg(full), "bfloat16")
        lay.register(paged.caches, paged.group)
        blocks = paged.blocks(p, prompt)
        lay.fill(paged.caches, str(path), 0, p, paged.slots(blocks, 0, p))
        for name, kv in paged.caches.items():
            if paged.group[name] == 0:
                assert bool((kv[NULL] == Paged.SENTINEL).all()), name          # the null block is never written
        back = paged.read(blocks, p)
        for i in full.lay.own:
            h = kv_heads(full, i) // 2
            for s in ("k", "v"):
                assert torch.equal(back[s][i], rows[s][i][rank * h:(rank + 1) * h]), (rank, s, i)
        out = tmp_path / "d.safetensors"
        lay.dump(paged.caches, str(out), paged.slots(blocks, 0, p))
        dumped.append(G.Gemma4File(f"{out}.tp{rank}"))
        with pytest.raises(ValueError, match="TP 2"):
            lay.register(Paged(full).caches, paged.group)
    for i in full.lay.own:
        n0 = dumped[0].meta.first[i]
        for j, s in enumerate(("k", "v")):
            got = torch.cat([f.kv(i, slice(None), n0, p)[j] for f in sorted(dumped, key=lambda f: f.meta.head0[i])])
            assert torch.equal(got, rows[s][i]), (s, i)


def tensor_bytes(path: Path) -> int:
    """A safetensors file's size without its header."""
    with open(path, "rb") as f:
        return path.stat().st_size - 8 - int.from_bytes(f.read(8), "little")


def test_producer_sizes_a_prefix_by_its_file(pair) -> None:  # noqa: ANN001
    """``PrefixProducer`` budgets a Gemma-4 prefix at its file's bytes: full layers per position, sliding layers their
    last W - 1 rows once (no ``h`` slot), so long documents share ``shm_gb`` instead of building one at a time."""
    src, full, sm = pair
    light = Gemma4Adapter.layout_only(full.spec)
    plug = arch.for_kind("gemma4")
    lens = (5, W - 1, W + 15, 400)
    reqs = [GenRequest(row_id=f"r{n}", prompt_ids=(1,) * (n + 2), messages=None, thinking=False, max_new=1,
                       sampling=None, seed=0, stop_ids=frozenset(),
                       prefix=MappedPrefix(key=f"k{n}", ids=(1,) * n, source=src, slot_map=sm, map_dtype="fp32"))
            for n in lens]
    est = [d.est for d in V.PrefixProducer(light, Path("/nonexistent"), 1, None, plugin=plug).docs(reqs)]
    assert est == [plug.file_bytes(light, n) for n in lens]
    lay = full.lay
    sw, g = 4 * lay.kv_sw * lay.hd_sw * len(lay.sliding), 4 * lay.kv_g * lay.hd_g * len(lay.full)
    assert est == [g * n + sw * min(n, W - 1) for n in lens]
    assert est[-1] < 400 * light.cache.bytes_per_token() // 2      # the old estimate counted h and every sliding row


def kv_heads(full: Gemma4Adapter, layer: int) -> int:
    return full.lay.kv_sw if full.lay.is_sliding(layer) else full.lay.kv_g


def test_plugin_refusals(pair, tmp_path) -> None:  # noqa: ANN001
    src, full, sm = pair
    plug = arch.for_kind("gemma4")
    cfg = _cfg(full)
    paged = Paged(full)
    lay = plug.cache(cfg, "bfloat16")
    with pytest.raises(ValueError, match="cache layers"):
        lay.register({paged.names[0]: paged.caches[paged.names[0]]}, paged.group)
    lay.register(paged.caches, paged.group)
    rows = _rows(full, src, sm, _prompt(LENGTHS[1]), None)
    path = tmp_path / "f.safetensors"
    plug.save(path, rows)
    n = LENGTHS[1]
    blocks = paged.blocks(n + 2, n + 4)
    with pytest.raises(ValueError, match="up to position"):
        lay.fill(paged.caches, str(path), 0, n + 2, paged.slots(blocks, 0, n + 2))
    short = dict(rows)
    short["k"] = [x if x is None or not full.lay.is_sliding(i) else x[:, 1:] for i, x in enumerate(rows["k"])]
    short["v"] = [x if x is None or not full.lay.is_sliding(i) else x[:, 1:] for i, x in enumerate(rows["v"])]
    plug.save(path, short)
    with pytest.raises(ValueError, match="holds positions"):
        lay.fill(paged.caches, str(path), 0, n, paged.slots(paged.blocks(n, n + 2), 0, n))
    import types

    shared = types.SimpleNamespace(**{**cfg.to_dict(), "num_kv_shared_layers": 2,
                                      "per_layer_config": cfg.per_layer_config})
    with pytest.raises(ValueError, match="KV-shared"):
        plug.cache(shared, "bfloat16")


# ------------------------------------------------------------------------------------------------- end to end
SRV = VllmServer(name="gemma4-fake", model="tiny-gemma4-31b", port=1, devices=(0,), gpu_memory_utilization=0.5,
                 max_model_len=256, inflight=2, shm_gb=1.0, build_chunk=6, attempts=1)


class FakeGemmaServer:
    """vLLM's /v1/completions on the tiny 31b: fills fresh paged caches from the request's kv file with the plugin
    (as ``KvtInjectConnector`` does), then continues the prompt suffix greedily from exactly the rows a vLLM decode
    reads (sliding layers' last W - 1 positions); records the suffix logits per row and counts injected tokens."""

    def __init__(self, full: Gemma4Adapter) -> None:
        self.full, self.logits, self.bodies, self.injected = full, {}, [], 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f"vllm:external_prefix_cache_hits_total {float(self.injected)}\n")
        body = json.loads(request.content)
        self.bodies.append(body)
        kv, prompt = body["kv_transfer_params"], body["prompt"]
        n = int(kv["kvt_n_ctx"])
        self.injected += n
        paged = Paged(self.full)
        lay = arch.for_model_type("gemma4").cache(_cfg(self.full), "bfloat16")
        lay.register(paged.caches, paged.group)
        blocks = paged.blocks(n, len(prompt))
        lay.fill(paged.caches, kv["kvt_kv"], 0, n, paged.slots(blocks, 0, n))
        logits = continue_from(self.full, paged.read(blocks, n), prompt, n)
        row = body["user"].split("/", 1)[1]
        self.logits[row] = logits
        ids = logits[0].argmax(-1)[-body["max_tokens"]:].tolist()
        return httpx.Response(200, json={"choices": [{"index": 0, "text": "", "token_ids": ids,
                                                      "finish_reason": "length", "stop_reason": None}],
                                         "kv_transfer_params": {"kvt_fills": [{"local": 0, "injected": n,
                                                                               "n_ctx": n}]}})


def continue_from(full: Gemma4Adapter, rows: dict[str, list], prompt: list[int], n: int) -> torch.Tensor:
    """Logits of ``prompt[n:]`` on a kvt cache holding ``rows`` (key norm + RoPE applied) at positions [.., n)."""
    full_cls, tail_cls, _ = _layer_classes()
    layers = []
    for i in full.lay.own:
        k, v = rows["k"][i][None].contiguous(), rows["v"][i][None].contiguous()
        layers.append(tail_cls.filled_tail(W - 1, k, v, n) if full.lay.is_sliding(i) else full_cls.filled(k, v))
    from transformers.cache_utils import Cache

    cache = Cache(layers=layers)
    t = len(prompt)
    with torch.no_grad():
        return full.forward(torch.tensor([prompt[n:]]), cache, position_ids=torch.arange(n, t)[None],
                            logits_to_keep=t - n).logits


def test_vllm_generator_end_to_end(pair, roots, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    src, full, sm = pair
    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))
    d = V.run_dir(SRV)
    d.mkdir(parents=True)
    (d / V.SERVED).write_text(json.dumps({
        "engine": "vllm-0.32.0", "sampler": "vllm-0.32.0", "tp": "1", "served_model_name": SRV.model,
        "connector": code_digest(), "max_model_len": str(SRV.max_model_len), "vocab": "64", "model_type": "gemma4",
        "pid": "0"}))
    bridge.save_head_slots(full, HEAD)
    light = Gemma4Adapter.layout_only(full.spec)
    fake = FakeGemmaServer(full)
    g = V.VllmGenerator(SRV, tok=full.tok, loop=None, receiver=light,   # type: ignore[arg-type]
                        client=httpx.Client(transport=httpx.MockTransport(fake)))
    g.sleep = lambda s: None
    reqs, prefixes = [], {}
    for j, p in enumerate(LENGTHS):
        ids = _prompt(p, seed=10 + j)
        prefixes[f"d{j}|first"] = pre = MappedPrefix(key=f"map|d{j}", ids=ids, source=src, slot_map=sm,
                                                     map_dtype="fp32", head=HEAD)
        reqs.append(GenRequest(row_id=f"d{j}|first", prompt_ids=(*ids, 7, 8, 9), messages=None, thinking=False,
                               max_new=2, sampling=None, seed=j, stop_ids=frozenset({1}), prefix=pre))
    got = []
    g.run(reqs, lambda r: got.append(r), done=frozenset())
    assert sorted(r.row_id for r in got) == ["d0|first", "d1|first"] and all(r.error is None for r in got)
    assert g.plugin.name == "gemma4" and g.provenance()["kv"] == "bf16"
    for r in reqs:
        with torch.inference_mode():
            cache = r.prefix.build(full, SRV.build_chunk)
        t, n = len(r.prompt_ids), r.prefix.length
        with torch.no_grad():
            want = full.forward(torch.tensor([r.prompt_ids[n:]]), cache, position_ids=torch.arange(n, t)[None],
                                logits_to_keep=t - n).logits
        assert torch.equal(fake.logits[r.row_id], want), r.row_id
    assert not list((d / "kv").glob("*/*.safetensors"))
