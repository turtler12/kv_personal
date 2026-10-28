"""DeepSeek-V4 source capture on vLLM (CPU): the ``dsv4`` plugin's ``capture`` reads back exactly what ``fill`` wrote
(bf16 / fp8_ds_mla rows, fp8 / MXFP4 indexer keys, states without ``ape``); :class:`VllmSource` against a fake Flash
server (its HF prefill's rows filled into vLLM-shaped paged caches, then captured) yields the HF slots at the positions
the cache keeps, and a mapped V4-Pro prefix built through it equals the HF-source build up to bf16 noise."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import torch

from kvt.config.schema import VllmServer
from kvt.evals.arms import MappedPrefix
from kvt.gen import vllm as V
from kvt.gen.vllm_source import VllmSource, embedding
from kvt.maps import bridge, tokfeat
from kvt.models.base import Placement
from kvt.models.dsv4 import Dsv4Adapter
from kvt_vllm import arch, code_digest, tokenizer_sha
from kvt_vllm import dsv4 as D
from kvt_vllm import layout as L
from tests.fixtures.tiny_models import build
from tests.models_dsv4.test_dsv4 import _ids, _stage1
from tests.models_dsv4.test_dsv4_vllm import Paged, _expected, _layout, _prefix, _rows

CPU = Placement(devices=("cpu",))
BLOCKS = ("csa", "csa_index", "hca")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """(fixtures, HF adapters, Flash -> Pro stage-1 map)."""
    base = tmp_path_factory.mktemp("dsv4_capture")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        fx = {n: build(n, base / "tiny") for n in ("dsv4_flash", "dsv4_pro")}
        ads = {n: Dsv4Adapter.load(f.spec, CPU) for n, f in fx.items()}
        smap, _ = _stage1(ads["dsv4_flash"], ads["dsv4_pro"], base)
        yield fx, ads, smap


@pytest.fixture(autouse=True)
def run_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))


# ------------------------------------------------------------------------------------------------- the plugin
@pytest.mark.parametrize("name", ["dsv4_pro", "dsv4_flash"])
@pytest.mark.parametrize("dtype, fmt", [("bfloat16", "fp8"), ("fp8_ds_mla", "fp8"), ("bfloat16", "mxfp4")])
@pytest.mark.parametrize("n", [5, 29, 32, 37])
def test_capture_reads_back_what_fill_wrote(tiny, tmp_path: Path, name: str, dtype: str, fmt: str, n: int) -> None:
    """fill -> capture: every kept row as the cache holds it (bf16 rows bitwise, states fp32 that round to the bf16
    rows), slot by slot as ``cache_rows``; the rows file keeps the prefix length and the zero-row slots."""
    fx, ads, _ = tiny
    a = ads[name]
    p, _ = _prefix(fx[name], a, n)
    rows = _rows(Dsv4Adapter.layout_only(a.spec), p)
    f = tmp_path / "f.safetensors"
    plug = arch.for_kind("dsv4")
    plug.save(f, rows)
    paged = Paged(a, dtype, fmt)
    lay = _layout(a, paged, dtype)
    blocks = paged.blocks(n, n + 1)
    slots = paged.slots(blocks, 0, n)
    lay.fill(paged.caches, str(f), 0, n, slots)
    got = lay.capture(paged.caches, slots)
    assert set(got) == {s for s, per in rows.items() if any(x is not None for x in per)}
    assert set(got) <= set(plug.captured)
    kinds = D.Dsv4File(f).meta.kinds
    for kind, names in D.SLOTS.items():
        for i, k in enumerate(kinds):
            slot = D._slot_of(kind, k, names)
            if slot is None:
                assert all(got.get(s, [None] * len(kinds))[i] is None for s in names), (kind, i)
                continue
            x, want = got[slot][i], _expected(rows, a, dtype, fmt, kind, slot, i)
            assert x.shape == want.shape and x.device.type == "cpu", (slot, i)
            if kind in ("state", "istate"):
                assert x.dtype == torch.float32 and torch.equal(x.bfloat16(), rows[slot][i]), (slot, i)
            else:
                assert x.dtype == torch.bfloat16 and torch.equal(x, want), (slot, i)
    out = tmp_path / "cap.safetensors"
    assert L.save_rows(out, got, n=n, extra={"revision": "r"}) == n
    back = L.RowsFile(out)
    assert back.n == n and back.extra == {"revision": "r"}
    for s, per in got.items():
        for i, x in enumerate(per):
            assert back.has(s, i) == (x is not None), (s, i)
            if x is not None:
                assert torch.equal(back.get(s, i, 0, n), x), (s, i)
    with pytest.raises(ValueError, match="share one length"):
        L.save_rows(out, got)
    with pytest.raises(ValueError, match="hold up to"):
        L.save_rows(out, {"swa": [torch.zeros(n + 1, 4)]}, n=n)


def test_round_trip_of_the_fp8_indexer_keys() -> None:
    plug = arch.for_kind("dsv4")
    x = torch.randn(2, 3, 128, generator=torch.Generator().manual_seed(0)).bfloat16()
    y = plug.round_trip("csa_index", x)
    assert y.shape == x.shape and y.dtype == x.dtype and not torch.equal(x, y)
    assert float((y.float() - x.float()).norm() / x.float().norm()) < 0.03
    assert torch.equal(plug.round_trip("csa_index", y), y)
    with pytest.raises(ValueError, match="bf16"):
        plug.round_trip("swa", x)


# ------------------------------------------------------------------------------------------------- the source
class FakeV4:
    """vLLM's /v1/completions on the tiny Flash: its HF prefill's kept rows filled into vLLM-shaped paged caches by
    the ``dsv4`` plugin, then captured into the rows file, as the connector writes it after the request."""

    def __init__(self, a: Dsv4Adapter, root: Path) -> None:
        self.a, self.root, self.bodies = a, root, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        body = json.loads(request.content)
        self.bodies.append(body)
        ids, kv = body["prompt"], body["kv_transfer_params"]
        n = len(ids)
        assert body["max_tokens"] == 1 and kv["kvt_capture_n"] == n
        with torch.no_grad():
            rows = self.a.cache_rows(self.a.prefill(torch.tensor([ids])).cache, n)
        f = self.root / f"in{len(self.bodies)}.safetensors"
        arch.for_kind("dsv4").save(f, rows)
        paged = Paged(self.a, "bfloat16")
        lay = _layout(self.a, paged, "bfloat16")
        slots = paged.slots(paged.blocks(n, n + 1, seed=len(self.bodies)), 0, n)
        lay.fill(paged.caches, str(f), 0, n, slots)
        f.unlink()
        L.save_rows(kv["kvt_capture"], lay.capture(paged.caches, slots), n=n,
                    extra={"capture": "vllm", "revision": self.a.spec.revision, "connector": code_digest()})
        return httpx.Response(200, json={"choices": [{"text": "x"}], "kv_transfer_params": {
            "kvt_capture": kv["kvt_capture"]}})


def _source(a: Dsv4Adapter, root: Path) -> tuple[VllmSource, FakeV4]:
    srv = VllmServer(name="v4-flash-srv", model=a.spec.name, port=1, devices=(0,), gpu_memory_utilization=0.85,
                     max_model_len=4096, inflight=1, shm_gb=1.0, build_chunk=4096, attempts=2)
    d = V.run_dir(srv)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"engine": "vllm-0.32.0", "served_model_name": srv.model, "connector": code_digest(),
           "max_model_len": str(srv.max_model_len), "tp": "1", "model_type": "deepseek_v4",
           "revision": a.spec.revision, "tokenizer": tokenizer_sha(a.spec.tokenizer_id), "pid": "0"}
    (d / V.SERVED).write_text(json.dumps(rec))
    fake = FakeV4(a, root)
    s = VllmSource(srv, a.spec, client=httpx.Client(transport=httpx.MockTransport(fake)))
    s.sleep = lambda _t: None
    return s, fake


def _nrmse(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))


@pytest.mark.parametrize("n", [29, 37])
def test_vllm_source_yields_the_hf_slots_at_the_kept_positions(tiny, tmp_path: Path, n: int) -> None:
    """Captured rows -> slots: the HF ``to_slots`` at every position the cache keeps (block slots: every column, each
    block expanded), zeros elsewhere; ranges equal the whole capture."""
    fx, ads, smap = tiny
    flash = ads["dsv4_flash"]
    src, fake = _source(flash, tmp_path)
    assert src.cache == flash.cache and src.kind == "dsv4"
    assert set(src.captured()) == set(flash.cache.slot_names)
    src.check_map(smap)
    ids = _ids(fx["dsv4_flash"], n, seed=5)
    with torch.no_grad():
        ref = flash.capture_slots(ids)
        got = src.capture_slots(ids)
    assert set(got) == set(ref)
    for s, per in ref.items():
        for i, r in enumerate(per):
            g = got[s][i]
            assert (g is None) == (r is None), (s, i)
            if r is None:
                continue
            assert g.shape == r.shape and g.dtype == r.dtype, (s, i)
            at = src.kept(s, i, n)
            cols = torch.arange(n) if s in BLOCKS else at
            tol = 0.1 if s == "csa_index" else 1e-2               # fp8 indexer keys in vLLM's cache
            if len(cols):
                assert _nrmse(g[:, cols], r[:, cols]) < tol, (s, i)
            rest = torch.ones(n, dtype=torch.bool)
            rest[cols] = False
            assert not g[:, rest].any(), (s, i)
    with torch.no_grad():
        parts = list(src.capture_chunks(ids, stride=1, chunk=8))
    assert len(parts) == -(-n // 8)
    for s in got:
        for i, x in enumerate(got[s]):
            if x is not None:
                assert torch.equal(torch.cat([p[s][i] for p in parts], dim=1), x), (s, i)
    assert len(fake.bodies) == 2 and not list((V.run_dir(src.server) / "capture").glob("*"))   # files consumed
    assert torch.equal(embedding(flash.spec), tokfeat.table(flash).cpu())


def test_kept_columns_are_the_rows_the_cache_keeps(tiny) -> None:
    _, ads, _ = tiny
    a = ads["dsv4_flash"]
    lay = a.lay
    for n in (5, 29, 32, 37):
        for s in a.cache.slots:
            for i in s.layers:
                at = a.kept_columns(s.name, i, n)
                if s.name in ("swa", "swa_main"):
                    want = min(n, lay.keep)
                elif s.name in BLOCKS:
                    want = n // lay.rate(i)
                else:
                    want = D.state_rows(lay.rate(i), n)
                assert len(at) == want and (not len(at) or int(at.max()) < n), (s.name, i, n)
    with pytest.raises(ValueError, match="keeps"):
        a.slots_from_rows({"swa": [None, None, torch.zeros(3, a.lay.head_dim)]}, 29, torch.arange(29))


@pytest.mark.parametrize("chunk", [None, 8])
def test_mapped_prefix_through_vllm_source_equals_the_hf_build(tiny, tmp_path: Path, chunk: int | None) -> None:
    """The Flash -> Pro stage-1 map over the captured rows gives the HF-source build's receiver rows (every kept row
    the decode reads), up to the bf16 rounding of a RoPE'd row and the indexer keys' fp8."""
    fx, ads, smap = tiny
    flash, pro = ads["dsv4_flash"], ads["dsv4_pro"]
    light = Dsv4Adapter.layout_only(pro.spec)
    src, _ = _source(flash, tmp_path)
    src.check_map(smap)
    tokfeat.enable(src, tokfeat.map_kind(smap))
    n = 37
    ids = _ids(fx["dsv4_pro"], n, seed=7)[0].tolist()
    head = tuple(fx["dsv4_pro"].start_ids)
    bridge.save_head_slots(pro, head)
    rows = []
    for a in (flash, src):
        p = MappedPrefix(key="k", ids=tuple(ids), source=a, slot_map=smap, map_dtype="fp32", head=head)
        with torch.inference_mode():
            rows.append(light.cache_rows(p.build(light, chunk), n))
    want, got = rows
    assert set(got) == set(want)
    for s, per in want.items():
        for i, w in enumerate(per):
            g = got[s][i]
            assert (g is None) == (w is None), (s, i)
            if w is None or not w.numel():
                continue
            assert g.shape == w.shape and g.dtype == w.dtype, (s, i)
            assert _nrmse(g, w) < (0.1 if s == "csa_index" else 2e-2), (s, i, _nrmse(g, w))


def test_source_gate_compares_the_kept_positions_only(tiny, tmp_path: Path) -> None:
    from kvt_vllm.gates import source_gate as G

    fx, ads, _ = tiny
    flash = ads["dsv4_flash"]
    src, _ = _source(flash, tmp_path)
    ids = _ids(fx["dsv4_flash"], 29, seed=2)
    with torch.no_grad():
        ref, got = flash.capture_slots(ids), src.capture_slots(ids)
    names = [s for s in src.captured() if s != "csa_index"]
    whole, kept = G.compare(got, ref, names), G.compare(got, ref, names, src.kept)
    assert max(r[1] for s in names for r in kept[s]) < 1e-2
    assert max(r[1] for r in whole["swa"]) > 0.5                     # rows the capture never holds count as misses
    plug = arch.for_model_type(src.model_type)
    assert plug.quantised == ("csa_index",) and "csa_index" in src.captured()


def test_captured_slots_are_the_sources_own(tiny) -> None:
    """A source without sliding-only layers (V4-Pro) captures no ``swa_main``."""
    _, ads, _ = tiny
    for a in ads.values():
        vs = VllmSource.__new__(VllmSource)
        vs.cache, vs.model_type = a.cache, "deepseek_v4"
        assert set(vs.captured()) == set(a.cache.slot_names)
        assert ("swa_main" in vs.captured()) == bool(a.lay.of("sliding_attention"))
