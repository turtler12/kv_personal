"""The ``dsv4`` vLLM cache plugin (CPU): the quantisers and byte layouts at the real geometry (fp8_ds_mla 584 B rows,
fp8 / MXFP4 indexer keys), then tiny V4-Pro / V4-Flash mapped prefixes filled into vLLM-shaped paged caches (padded
pages, null blocks before the sliding windows, bf16 or fp8_ds_mla rows, TP 1 / 2): exactly the rows kept, nothing else
written, dumped back; a decode continuing from the bf16 cache vLLM holds equals kvt's mapped cache bitwise."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch

from kvt.evals.arms import MappedPrefix
from kvt.maps import bridge
from kvt.models.base import Placement
from kvt.models.dsv4 import Dsv4Adapter
from kvt_vllm import arch
from kvt_vllm import dsv4 as D
from kvt_vllm import layout as L
from tests.fixtures.tiny_models import build
from tests.models_dsv4.test_dsv4 import _ids, _self_map

CPU = Placement(devices=("cpu",))
GROUPS = dict(ds_group=8, index_group=16, fp4_group=8)   # tiny head 32 = 24 nope + 8 rope, indexer keys 16 dims
NULL, NB, SENTINEL = 0, 40, 0x77
LENGTHS = (5, 29, 37)          # inside the window; several CSA / HCA blocks, open blocks of both


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("dsv4_vllm")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        fx = {n: build(n, base / "tiny") for n in ("dsv4_flash", "dsv4_pro")}
        yield fx, {n: Dsv4Adapter.load(f.spec, CPU) for n, f in fx.items()}


def _prefix(fx, a: Dsv4Adapter, n: int, seed: int = 3):  # noqa: ANN001, ANN202
    ids = _ids(fx, n, seed=seed)
    head = list(fx.start_ids) + [int(ids[0, len(fx.start_ids)])]
    bridge.save_head_slots(a, head)
    return MappedPrefix(key=f"k{n}", ids=tuple(ids[0].tolist()), source=a, slot_map=_self_map(a, 0.9, 0.01),
                        map_dtype="fp32", head=tuple(head)), ids


def _rows(receiver: Dsv4Adapter, p: MappedPrefix) -> dict:
    with torch.inference_mode():
        return receiver.cache_rows(p.build(receiver, None), p.length)


# ------------------------------------------------------------------------------------------------- real geometry
def test_fp8_ds_mla_bytes_at_the_real_geometry() -> None:
    """One 584-byte V4 row: 448 fp8 nope bytes then 64 bf16 rope dims at token * 576, its 7 ue8m0 exponents + a zero
    pad at block_size * 576 + token * 8; a padded page's tail is never written."""
    g = torch.Generator().manual_seed(0)
    rows = (torch.randn(3, 512, generator=g) * torch.tensor([1e-3, 1.0, 40.0])[:, None]).bfloat16()
    bs, page = 64, 64 * 584
    buf = torch.full((4, page + 64), SENTINEL, dtype=torch.uint8)
    c = buf.as_strided((4, bs, 584), (buf.stride(0), 584, 1))
    cell = torch.tensor([5, 64 + 63, 3 * 64])
    D.write_ds(c, cell, rows, 64, 64)
    for r, s in enumerate(cell.tolist()):
        b, o = divmod(s, bs)
        x = rows[r, :448].float().reshape(7, 64)
        e = torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / 448.0))
        q = (x / torch.exp2(e)[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).flatten()
        assert torch.equal(buf[b, o * 576:o * 576 + 448], q)
        assert torch.equal(buf[b, o * 576 + 448:o * 576 + 576], rows[r, 448:].contiguous().view(torch.uint8))
        assert torch.equal(buf[b, bs * 576 + o * 8:bs * 576 + o * 8 + 8],
                           torch.cat([(e + 127).to(torch.uint8), torch.zeros(1, dtype=torch.uint8)]))
    assert bool((buf[:, page:] == SENTINEL).all())
    back = D.read_ds(c, cell, 512, 64, 64)
    assert torch.equal(back[:, 448:], rows[:, 448:])
    assert float((back.float() - rows.float()).abs().max() / rows.float().abs().amax(-1).max()) < 0.07
    assert torch.equal(D.read_ds(c, cell, 512, 64, 64), back)   # dequantised values re-encode to themselves
    D.write_ds(c, cell, back, 64, 64)
    assert torch.equal(D.read_ds(c, cell, 512, 64, 64), back)


@pytest.mark.parametrize("fmt, width, group", [("fp8", 132, 128), ("mxfp4", 68, 32)])
def test_indexer_keys_at_the_real_geometry(fmt: str, width: int, group: int) -> None:
    """Indexer caches: every token's values (128 fp8 / 64 packed e2m1 bytes), then every token's scales (one fp32 /
    four ue8m0 bytes); the MXFP4 pack puts element 2k in the low nibble."""
    g = torch.Generator().manual_seed(1)
    k = torch.randn(4, 128, generator=g).bfloat16()
    assert D.index_format(width, 128, 128, 32) == fmt
    buf = torch.full((2, 64 * width + 32), SENTINEL, dtype=torch.uint8)
    c = buf.as_strided((2, 64, width), (buf.stride(0), width, 1))
    cell = torch.tensor([0, 1, 63, 64])
    D.write_index(c, cell, k, fmt, group)
    vw = 128 if fmt == "fp8" else 64
    b, o = 0, 63
    if fmt == "fp8":
        scale = buf[b, 64 * vw + o * 4:64 * vw + o * 4 + 4].view(torch.float32)
        amax = k[2].float().abs().max()
        assert float(scale) == float(2.0 ** torch.ceil(torch.log2(amax / 448.0)))
    else:
        e = buf[b, 64 * vw + o * 4:64 * vw + o * 4 + 4].float() - 127
        lo = buf[b, o * vw] & 15
        want = D.e2m1_codes(k[2, :1].float() / torch.exp2(e[0]))
        assert int(lo) == int(want[0])
    assert bool((buf[:, 64 * width:] == SENTINEL).all())
    back = D.read_index(c, cell, 128, fmt, group)
    err = float((back - k.float()).norm() / k.float().norm())
    assert err < (0.03 if fmt == "fp8" else 0.15)
    D.write_index(c, cell, back, fmt, group)
    assert torch.equal(D.read_index(c, cell, 128, fmt, group), back)


def test_e2m1_rounds_to_nearest_even() -> None:
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 9.0, -0.75, -0.0, 0.3, 2.9])
    want = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -1.0, -0.0, 0.5, 3.0])
    got = D.e2m1_values(D.e2m1_codes(x))
    assert torch.equal(got, want) and torch.equal(torch.signbit(got), torch.signbit(want))


def test_rates_from_either_config_form() -> None:
    deepseek = types.SimpleNamespace(num_hidden_layers=4, compress_ratios=[0, 4, 128, 4, 0])
    hf = types.SimpleNamespace(num_hidden_layers=3, layer_types=["sliding_attention", "compressed_sparse_attention",
                                                                 "heavily_compressed_attention"],
                               compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 128})
    assert D.layer_rates(deepseek) == (1, 4, 128, 4) and D.layer_rates(hf) == (1, 4, 128)
    assert [D.state_rows(4, n) for n in (3, 4, 7, 8)] == [3, 4, 7, 4]
    assert [D.state_rows(128, n) for n in (5, 128, 300)] == [5, 0, 44]


# ------------------------------------------------------------------------------------------------- paged caches
class Paged:
    """One TP rank's vLLM caches of a tiny V4: groups swa (block 4 tokens, window W), compressed rows per rate and
    indexer keys (block 16 tokens), compressor states per kind (block 4 / 4 / 2 tokens, window coff * rate); each
    layer a strided view of its own byte buffer with padded pages; the sliding groups' early blocks are null."""

    def __init__(self, a: Dsv4Adapter, dtype: str, fmt: str = "fp8") -> None:
        lay = a.lay
        self.rates = tuple(1 if t == "sliding_attention" else lay.rate(i) for i, t in enumerate(lay.types))
        hd, rope, ix = lay.head_dim, lay.rope_dim, lay.index_dim
        row = (hd * 2, torch.bfloat16) if dtype == "bfloat16" else (D.ds_width(hd, rope, GROUPS["ds_group"]),
                                                                   torch.uint8)
        idx = ix + ix // GROUPS["index_group"] * 4 if fmt == "fp8" else ix // 2 + ix // GROUPS["fp4_group"]
        self.caches, self.group, self.raw, self.bs, self.window = {}, {}, {}, [], []
        gid: dict[tuple[str, int], int] = {}
        for i, r in enumerate(self.rates):
            pre = f"model.layers.{i}.attn"
            for kind in D.Dsv4Cache.kinds_of(types.SimpleNamespace(rates=self.rates), i):
                coff = 2 if r == 4 else 1
                bs, win, cell_bytes, dt = {
                    "swa": (4, lay.window, *row),
                    "kv": (16, 0, *row),
                    "index": (16, 0, idx, torch.uint8),
                    "state": (4 if r == 4 else 2, coff * r, 4 * 2 * coff * hd, torch.float32),
                    "istate": (4, 2 * r, 4 * 4 * ix, torch.float32)}[kind]
                g = gid.setdefault((kind, r if kind in ("kv", "state") else 0), len(gid))
                if g == len(self.bs):
                    self.bs.append(bs)
                    self.window.append(win)
                n_cells = bs // r if kind in ("kv", "index") else bs
                page = n_cells * cell_bytes
                buf = torch.full((NB, page + 16), SENTINEL, dtype=torch.uint8)
                v = buf.as_strided((NB, 1, n_cells, cell_bytes), (buf.stride(0), page, cell_bytes, 1))
                name = pre + dict(D.SUFFIX)[kind][len(".attn"):] if kind != "kv" else pre
                self.caches[name] = v.view(dt)
                self.group[name] = g
                self.raw[name] = buf

    def blocks(self, n: int, prompt: int, seed: int = 0) -> list[list[int]]:
        """Block ids per group as vLLM allocates them: null blocks wholly before a sliding group's window."""
        out = []
        g = torch.Generator().manual_seed(seed)
        for bs, win in zip(self.bs, self.window, strict=True):
            need = -(-prompt // bs)
            skipped = max(0, n - win + 1) // bs if win else 0
            real = (torch.randperm(NB - 1, generator=g)[:need - skipped] + 1).tolist()
            out.append([NULL] * skipped + real)
        return out

    def slots(self, blocks: list[list[int]], start: int, end: int) -> list[torch.Tensor]:
        return [L.slots_for(b, bs, start, end) for b, bs in zip(blocks, self.bs, strict=True)]

    def bind(self, layout: D.Dsv4Cache, a: Dsv4Adapter) -> None:
        mods = {}
        for i, layer in enumerate(a.decoder_layers()):
            c = layer.self_attn.compressor
            if c is None:
                continue
            ix = getattr(c, "indexer", None)
            mods[f"model.layers.{i}.attn"] = types.SimpleNamespace(
                compressor=types.SimpleNamespace(ape=c.position_bias.detach()),
                indexer=None if ix is None else types.SimpleNamespace(
                    compressor=types.SimpleNamespace(ape=ix.position_bias.detach())))
        layout.bind(mods, {n: self.bs[g] for n, g in self.group.items()})

    def untouched(self, name: str, blocks: list[list[int]]) -> bool:
        """Every byte of the blocks this request does not own (the null block included) and of every page's padding is
        the sentinel."""
        raw = self.raw[name]
        mine = set(blocks[self.group[name]]) - {NULL}
        pad = raw[:, raw.shape[1] - 16:]
        return bool((pad == SENTINEL).all()) and all(bool((raw[b] == SENTINEL).all()) for b in range(NB)
                                                     if b not in mine)


def _layout(a: Dsv4Adapter, paged: Paged, dtype: str) -> D.Dsv4Cache:
    from kvt.models import registry

    lay = D.Dsv4Cache(registry.hf_config(a.spec), dtype, **GROUPS)
    paged.bind(lay, a)
    lay.register(paged.caches, paged.group)
    return lay


def _expected(rows: dict, a: Dsv4Adapter, dtype: str, fmt: str, kind: str, slot: str, i: int) -> torch.Tensor:
    """What the paged cache holds for kvt rows ``rows[slot][i]``, dequantised."""
    x = rows[slot][i]
    if kind == "index":
        g = GROUPS["index_group"] if fmt == "fp8" else GROUPS["fp4_group"]
        q = D.fp8_quant(x, g) if fmt == "fp8" else D.fp4_quant(x, g)
        if fmt == "fp8":
            v = q[0].view(torch.float8_e4m3fn).float().reshape(len(x), -1, g) * q[1][..., None]
            return v.reshape(x.shape).bfloat16()
        return D.fp4_dequant(*q, g).bfloat16()
    if kind in ("state", "istate"):
        return x.float()
    if dtype == "bfloat16":
        return x
    nope = a.lay.head_dim - a.lay.rope_dim
    vals, exps = D.ds_quant(x[:, :nope], GROUPS["ds_group"])
    return torch.cat([D.ds_dequant(vals, exps, GROUPS["ds_group"]).bfloat16(), x[:, nope:]], 1)


@pytest.mark.parametrize("name", ["dsv4_pro", "dsv4_flash"])
@pytest.mark.parametrize("dtype, fmt", [("bfloat16", "fp8"), ("fp8_ds_mla", "fp8"), ("bfloat16", "mxfp4")])
@pytest.mark.parametrize("n", LENGTHS)
def test_fill_writes_exactly_the_kept_rows(models, tmp_path: Path, name: str, dtype: str, fmt: str, n: int) -> None:
    fx, ads = models
    a = ads[name]
    p, _ = _prefix(fx[name], a, n)
    light = Dsv4Adapter.layout_only(a.spec)
    rows = _rows(light, p)
    plug = arch.for_kind("dsv4")
    assert arch.for_model_type("deepseek_v4").name == plug.name == "dsv4"
    f = tmp_path / "f.safetensors"
    assert plug.save(f, rows, extra={"prefix": p.key}) == f.stat().st_size
    assert plug.file_bytes(light, n) == plug.file_bytes(a, n) == _tensor_bytes(f)
    full = tmp_path / "full.safetensors"
    plug.save(full, _rows(a, p))
    assert _tensor_bytes(full) == _tensor_bytes(f) and _same_file(full, f)
    paged = Paged(a, dtype, fmt)
    lay = _layout(a, paged, dtype)
    assert lay.index_fmt == fmt
    blocks = paged.blocks(n, n + 5)
    lay.fill(paged.caches, str(f), 0, n, paged.slots(blocks, 0, n))
    for cname in paged.caches:
        assert paged.untouched(cname, blocks), cname
    out = tmp_path / "dump.safetensors"
    lay.dump(paged.caches, str(out), paged.slots(blocks, 0, n))
    back = D.Dsv4File(out).cache_rows()
    for kind, slots in D.SLOTS.items():
        for i, k in enumerate(D.Dsv4File(f).meta.kinds):
            slot = D._slot_of(kind, k, slots)
            if slot is None:
                continue
            want = _expected(rows, a, dtype, fmt, kind, slot, i)
            got = back[slot][i]
            if got is None:
                assert want.shape[0] == 0, (slot, i)
                continue
            if kind in ("state", "istate"):   # (gate + ape) - ape in fp32: bf16-exact, fp32 within an ulp of the sum
                assert torch.equal(got.bfloat16(), rows[slot][i]), (slot, i)
                assert torch.equal(got[:, :got.shape[1] // 2], want[:, :got.shape[1] // 2]), (slot, i)
            else:
                assert got.dtype == torch.bfloat16 and torch.equal(got, want), (slot, i)
    again = Paged(a, dtype, fmt)
    lay2 = _layout(a, again, dtype)
    lay2.fill(again.caches, str(out), 0, n, again.slots(blocks, 0, n))       # the dump fills the same values back
    out2 = tmp_path / "dump2.safetensors"
    lay2.dump(again.caches, str(out2), again.slots(blocks, 0, n))
    b2 = D.Dsv4File(out2).cache_rows()
    for s in back:
        for x, y in zip(back[s], b2[s], strict=True):
            assert (x is None) == (y is None) and (x is None or torch.equal(x.bfloat16(), y.bfloat16())), s


def _tensor_bytes(path: Path) -> int:
    with open(path, "rb") as fh:
        return path.stat().st_size - 8 - int.from_bytes(fh.read(8), "little")


def _same_file(a: Path, b: Path) -> bool:
    x, y = D.Dsv4File(a).cache_rows(), D.Dsv4File(b).cache_rows()
    return x.keys() == y.keys() and all((u is None and v is None) or torch.equal(u, v)
                                        for s in x for u, v in zip(x[s], y[s], strict=True))


def test_fill_from_a_later_start_writes_only_later_positions(models, tmp_path: Path) -> None:
    """A fill of [start, n) (local rows before ``start``) writes the kept rows at positions >= start only: blocks whose
    first token is >= start, state / sliding tails from start on."""
    fx, ads = models
    a = ads["dsv4_pro"]
    n, start = 37, 16
    p, _ = _prefix(fx["dsv4_pro"], a, n)
    f = tmp_path / "f.safetensors"
    arch.for_kind("dsv4").save(f, _rows(a, p))
    whole, part = Paged(a, "bfloat16"), Paged(a, "bfloat16")
    blocks = whole.blocks(n, n + 1)
    lay = _layout(a, whole, "bfloat16")
    lay.fill(whole.caches, str(f), 0, n, whole.slots(blocks, 0, n))
    _layout(a, part, "bfloat16").fill(part.caches, str(f), start, n, part.slots(blocks, start, n))
    for cname, (kind, i, g) in lay.layers.items():
        r = part.rates[i]
        m = lay._need(kind, i, n)
        pos = torch.arange(m) * r if kind in ("kv", "index") else torch.arange(n - m, n)
        cell = lay._cells(kind, i, L.slots_for(blocks[g], part.bs[g], 0, n), 0, pos)
        pc, wc = D.cells(part.caches[cname]), D.cells(whole.caches[cname])
        for q, c in zip(pos.tolist(), cell.tolist(), strict=True):
            x, y = pc[c // pc.shape[1], c % pc.shape[1]], wc[c // wc.shape[1], c % wc.shape[1]]
            if q >= start:
                assert torch.equal(x, y), (cname, q)
            else:
                assert bool((x.contiguous().view(torch.uint8) == SENTINEL).all()), (cname, q)


@pytest.mark.parametrize("dtype", ["bfloat16", "fp8_ds_mla"])
def test_decode_continues_from_the_vllm_cache(models, tmp_path: Path, dtype: str) -> None:
    """Rows read back from the paged caches rebuild a kvt cache whose continuation logits equal kvt's mapped cache
    bitwise (bf16 rows; the tiny indexer selects every block, so its fp8 keys do not enter), or (fp8_ds_mla) those of
    kvt's cache with the rows fake-quantised."""
    fx, ads = models
    a = ads["dsv4_pro"]
    n, extra = 29, 6
    p, ids = _prefix(fx["dsv4_pro"], a, n)
    with torch.inference_mode():
        mapped = p.build(a, None)
    rows = a.cache_rows(mapped, n)
    f = tmp_path / "f.safetensors"
    arch.for_kind("dsv4").save(f, rows)
    paged = Paged(a, dtype)
    lay = _layout(a, paged, dtype)
    blocks = paged.blocks(n, n + extra)
    lay.fill(paged.caches, str(f), 0, n, paged.slots(blocks, 0, n))
    out = tmp_path / "d.safetensors"
    lay.dump(paged.caches, str(out), paged.slots(blocks, 0, n))
    back = D.Dsv4File(out).cache_rows()
    stored = {s: [None if x is None else x.bfloat16()[None] for x in per] for s, per in back.items()}
    for s, per in rows.items():   # zero-row tensors are not stored: give the empty ones back
        stored.setdefault(s, [None] * len(per))
        for i, x in enumerate(per):
            if x is not None and stored[s][i] is None:
                stored[s][i] = x[None, :0]
    with torch.no_grad():
        rebuilt = a._native_cache(stored, {}, n, torch.bfloat16, False)
    suffix = _ids(fx["dsv4_pro"], n + extra, seed=9)[:, n:]
    pos = torch.arange(n, n + extra)[None]
    with torch.no_grad():
        want = a.forward(suffix, mapped, position_ids=pos, logits_to_keep=extra).logits
        got = a.forward(suffix, rebuilt, position_ids=pos, logits_to_keep=extra).logits
    if dtype == "bfloat16":
        assert torch.equal(got, want)
        return
    fq = {s: [None if x is None else _fake_quant(a, s, x)[None] for x in per] for s, per in rows.items()}
    with torch.no_grad():
        ref = a.forward(suffix, a._native_cache(fq, {}, n, torch.bfloat16, False), position_ids=pos,
                        logits_to_keep=extra).logits
    assert torch.equal(got, ref) and not torch.equal(got, want)


def _fake_quant(a: Dsv4Adapter, slot: str, x: torch.Tensor) -> torch.Tensor:
    """kvt rows as an fp8_ds_mla cache holds them (sliding / block rows: nope through fp8 ue8m0 per group)."""
    if slot not in ("swa", "swa_main", "csa", "hca") or not x.shape[0]:
        return x
    nope = a.lay.head_dim - a.lay.rope_dim
    vals, exps = D.ds_quant(x[:, :nope], GROUPS["ds_group"])
    return torch.cat([D.ds_dequant(vals, exps, GROUPS["ds_group"]).bfloat16(), x[:, nope:]], 1)


def test_tp_ranks_fill_the_replicated_cache_and_rank0_dumps(models, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    fx, ads = models
    a = ads["dsv4_pro"]
    n = 29
    p, _ = _prefix(fx["dsv4_pro"], a, n)
    f = tmp_path / "f.safetensors"
    arch.for_kind("dsv4").save(f, _rows(a, p))
    filled = []
    for rank in (0, 1):
        monkeypatch.setattr(D, "tp_rank_world", lambda r=rank: (r, 2))
        paged = Paged(a, "fp8_ds_mla")
        lay = _layout(a, paged, "fp8_ds_mla")
        blocks = paged.blocks(n, n + 2)
        lay.fill(paged.caches, str(f), 0, n, paged.slots(blocks, 0, n))
        lay.dump(paged.caches, str(tmp_path / f"d{rank}.safetensors"), paged.slots(blocks, 0, n))
        filled.append(paged.raw)
    assert all(torch.equal(filled[0][k], filled[1][k]) for k in filled[0])
    assert (tmp_path / "d0.safetensors").exists() and not (tmp_path / "d1.safetensors").exists()


def test_refusals(models, tmp_path: Path) -> None:
    from kvt.models import registry

    fx, ads = models
    a = ads["dsv4_pro"]
    cfg = registry.hf_config(a.spec)
    with pytest.raises(ValueError, match="bf16 or fp8_ds_mla"):
        D.Dsv4Cache(cfg, "fp8")
    paged = Paged(a, "bfloat16")
    with pytest.raises(ValueError, match="bind"):
        D.Dsv4Cache(cfg, "bfloat16", **GROUPS).register(paged.caches, paged.group)
    lay = D.Dsv4Cache(cfg, "bfloat16", **GROUPS)
    paged.bind(lay, a)
    some = dict(list(paged.caches.items())[1:])
    with pytest.raises(ValueError, match="caches"):
        lay.register(some, paged.group)
    wrong = Paged(a, "fp8_ds_mla")
    paged.bind(lay, a)
    with pytest.raises(ValueError, match="does not hold"):
        lay.register(wrong.caches, wrong.group)
    lay2 = D.Dsv4Cache(cfg, "bfloat16", **GROUPS)
    lay2.bind({}, {k: paged.bs[g] for k, g in paged.group.items()})
    with pytest.raises(ValueError, match="ape"):
        lay2.register(paged.caches, paged.group)
    lay3 = D.Dsv4Cache(cfg, "bfloat16", **GROUPS)
    lay3.bind(lay._modules or {}, {k: 3 for k in paged.group})
    with pytest.raises(ValueError, match="block size"):
        lay3.register(paged.caches, paged.group)
    lay = _layout(a, paged, "bfloat16")
    p, _ = _prefix(fx["dsv4_pro"], a, 29)
    f = tmp_path / "f.safetensors"
    arch.for_kind("dsv4").save(f, _rows(a, p))
    blocks = paged.blocks(30, 31)
    with pytest.raises(ValueError, match="keeps"):        # a file made for another prefix length
        lay.fill(paged.caches, str(f), 0, 30, paged.slots(blocks, 0, 30))
    flash = ads["dsv4_flash"]
    q, _ = _prefix(fx["dsv4_flash"], flash, 29)
    g = tmp_path / "g.safetensors"
    arch.for_kind("dsv4").save(g, _rows(flash, q))
    with pytest.raises(ValueError, match="layer kinds"):
        lay.fill(paged.caches, str(g), 0, 29, paged.slots(paged.blocks(29, 30), 0, 29))
    h = tmp_path / "h.safetensors"          # local rows end inside a block the injected rows close: refused
    arch.for_kind("dsv4").save(h, _rows(a, p))
    blocks = paged.blocks(29, 30)
    with pytest.raises(ValueError, match="inside compressed block 0"):
        lay.fill(paged.caches, str(h), 2, 29, paged.slots(blocks, 2, 29))
