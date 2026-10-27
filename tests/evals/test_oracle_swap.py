"""``scripts/oracle_kv_swap.py`` on CPU: the K/V swap puts the receiver's own slot rows exactly where it says (tiny
Hunyuan-1.8B -> Hy3, fp32); with an identity map all four arms decode alike on the paged engine (tiny Hy3) and through
the eval rows (toy adapter), and the ``mapped`` arm's rows equal the eval path's (``run_loaded``)."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from h_evals_util import ChatTok, FakeBench, identity_map, item, make_spec, rules_with

from kvt.config.schema import BackendId, SpeedConfig
from kvt.engine.base import item_seed
from kvt.evals import benches
from kvt.evals.arms import MappedPrefix, NativePrefix
from kvt.evals.base import ArmId, ResultRow
from kvt.evals.run import Loaded, run_loaded
from kvt.gen.base import GenRequest
from kvt.gen.local import LocalGenerator
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.base import ModelAdapter, Placement
from kvt.store.rowlog import read_with_shards
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig
from tests.fixtures.tiny_models import build

CPU = Placement(devices=("cpu",))
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "oracle_kv_swap.py"
HEAD = 3


def _script():  # noqa: ANN202 - the script module
    spec = importlib.util.spec_from_file_location("oracle_kv_swap", SCRIPT)
    mod = sys.modules["oracle_kv_swap"] = importlib.util.module_from_spec(spec)   # type: ignore[arg-type]
    spec.loader.exec_module(mod)                                                # type: ignore[union-attr]
    return mod


ox = _script()


def _fp32(name: str, root: Path) -> ModelAdapter:
    from kvt.models.gqa import GqaAdapter, load_text_model

    fx = build(name, root)
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(replace(fx.spec, context_max=1024), model, dmap, CPU)


@pytest.fixture(scope="module")
def hy(tmp_path_factory: pytest.TempPathFactory) -> tuple[ModelAdapter, ModelAdapter]:
    root = tmp_path_factory.mktemp("tiny")
    return _fp32("hunyuan_v1_dense", root), _fp32("hy_v3", root)


def _random_map(src: ModelAdapter, tgt: ModelAdapter, seed: int = 0) -> SlotMap:
    g = torch.Generator().manual_seed(seed)
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=torch.eye(s.width) + 0.3 * torch.randn(s.width, s.width, generator=g), x_mean=None,
                           y_mean=None) for s in tgt.cache.slots for t in s.layers]
    return SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=tuple(layers), meta={})


def _kv(a: ModelAdapter, cache) -> list[tuple[torch.Tensor, torch.Tensor]]:  # noqa: ANN001
    return [(k.float(), v.float()) for k, v in a._kv(cache)]


def _close(x: torch.Tensor, y: torch.Tensor, rel: float = 1e-5) -> bool:
    return float((x - y).abs().max()) <= rel * float(y.abs().max())


def test_swap_puts_native_rows_in_the_named_slot(hy) -> None:  # noqa: ANN001
    """mapK_natV: values = the receiver's own, keys = the eval's mapped keys; natK_mapV the reverse; no swap = the
    eval's MappedPrefix. Head rows are native in every mapped arm."""
    src, tgt = hy
    sm = _random_map(src, tgt)
    ids = tuple(torch.randint(16, 97, (40,), generator=torch.Generator().manual_seed(3)).tolist())
    head = ids[:HEAD]
    native = _kv(tgt, NativePrefix("n", ids).build(tgt))
    mapped = _kv(tgt, MappedPrefix("m", ids, source=src, slot_map=sm, map_dtype="fp32", head=head).build(tgt))

    def swap(names: tuple[str, ...]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        p = ox.SwapPrefix("s", ids, source=src, slot_map=sm, map_dtype="fp32", head=head, native=names)
        return _kv(tgt, p.build(tgt))

    for (nk, nv), (mk, mv), (k0, v0), (k1, v1), (k2, v2) in zip(native, mapped, swap(()), swap(("v",)),
                                                                swap(("k",)), strict=True):
        assert not _close(mv, nv, 0.1) and not _close(mk, nk, 0.1)          # the map really differs
        assert _close(mk[:, :, :HEAD], nk[:, :, :HEAD]) and _close(mv[:, :, :HEAD], nv[:, :, :HEAD])
        assert _close(k0, mk) and _close(v0, mv)                            # no swap == the eval's mapped prefix
        assert _close(k1, mk) and _close(v1, nv)                            # mapped K + native V
        assert _close(k2, nk, 1e-4) and _close(v2, mv)                      # native K (RoPE round trip) + mapped V
    with pytest.raises(ValueError, match="slot v layer 0"):
        ox.swap_slots({"v": [torch.zeros(1, 4, 8)]}, {"v": [torch.zeros(1, 4, 6)]}, ["v"])


def test_identity_map_arms_decode_alike_on_the_paged_engine(hy) -> None:  # noqa: ANN001
    """Tiny Hy3 as its own source through an identity map: the four prefixes draw the plain prompts' greedy rows."""
    _, tgt = hy
    sm = identity_map(tgt)
    g = torch.Generator().manual_seed(5)
    docs = [torch.randint(16, 97, (n,), generator=g).tolist() for n in (40, 70)]
    qs = [torch.randint(16, 97, (n,), generator=g).tolist() for n in (4, 7)]
    head = tuple(docs[0][:HEAD])
    docs = [list(head) + d[HEAD:] for d in docs]

    def prefix(name: str, doc: list[int]):  # noqa: ANN202
        native = ox.ARMS[name]
        key = f"{name}|{len(doc)}"
        if native is None:
            return NativePrefix(key, tuple(doc))
        if not native:
            return MappedPrefix(key, tuple(doc), source=tgt, slot_map=sm, map_dtype="fp32", head=head)
        return ox.SwapPrefix(key, tuple(doc), source=tgt, slot_map=sm, map_dtype="fp32", head=head, native=native)

    def run(with_prefix: bool) -> dict[str, list[int]]:
        reqs = [GenRequest(row_id=f"{a}|{i}", prompt_ids=tuple(d + q), messages=None, thinking=False, max_new=10,
                           sampling=None, seed=item_seed(0, str(i)), stop_ids=frozenset(),
                           prefix=prefix(a, d) if with_prefix else None)
                for a in ox.ARMS for i, (d, q) in enumerate(zip(docs, qs, strict=True))]
        gen = LocalGenerator.from_adapter(tgt, speed=SpeedConfig(ring_slots=4, cuda_graphs=False),
                                          loop=rules_with().loop)
        out: dict[str, list[int]] = {}
        gen.run(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
        gen.close()
        return out

    plain, got = run(False), run(True)
    for i in range(len(docs)):
        want = plain[f"native|{i}"]
        assert len(want) == 10
        assert all(got[f"{a}|{i}"] == want for a in ox.ARMS), (i, {a: got[f"{a}|{i}"] for a in ox.ARMS}, want)


CFG = FakeConfig(layers=2, hidden=24, heads=2, kv_heads=1, head_dim=8, vocab=61, seed=5)


def test_run_arms_end_to_end_matches_the_eval_path(roots, monkeypatch) -> None:  # noqa: ANN001
    """run_arms + score_rows + write on the toy adapter with an identity map: every arm's rows equal; the mapped
    arm's rows equal ``run_loaded``'s mapped arm (same seeded sampler); greedy rows also agree across arms."""
    a = FakeAdapter.build(CFG)
    a.tok = ChatTok(61)
    items = [item(i, doc=f"d{i // 2}") for i in range(4)]
    monkeypatch.setitem(benches.BENCHES, "fakebench", FakeBench(name="fakebench", eval_items=items))
    spec = make_spec(budget_first=6, budget_retry=12, task_splits=False)
    rules = rules_with(context_cap=400)
    m = a.spec
    sm = identity_map(a)
    arm = ArmId(kind="mapped", label="map:ident", model=m.name, backend=BackendId(kind="hf"), source=m.name,
                pair="toy__toy", map_digest=sm.digest(), map_dtype="fp32", map_run_key="0" * 16)
    speed = SpeedConfig(ring_slots=2, cuda_graphs=False)

    def loaded() -> Loaded:
        gen = LocalGenerator.from_adapter(a, speed=speed, loop=rules.loop)
        return Loaded(model=m, tok=a.tok, decoder=a, source=a, slot_map=sm, generator=gen)

    ld = loaded()
    with torch.no_grad():
        path = run_loaded(spec, arm, ld, models={m.name: m}, n=4, items="eval", shard=None, n_shards=1, speed=speed,
                          rules=rules)
    ld.generator.close()
    _, raw = read_with_shards(path)
    from kvt.evals.generate import merge_retry

    want = merge_retry({rid: ResultRow.from_json(r) for rid, r in raw.items()})
    for sampling in (m.sampling, ox.greedy_profiles()):
        ld = loaded()
        with torch.no_grad():
            rows = ox.run_arms(spec, items, arm, ld, rules=rules, sampling=sampling)
        ld.generator.close()
        assert set(rows) == set(ox.ARMS) and all(set(r) == {it.id for it in items} for r in rows.values())
        for name in ox.ARMS:
            for it in items:
                x, y = rows[name][it.id], rows["native"][it.id]
                assert (x.text, x.finish, x.gen_tokens) == (y.text, y.finish, y.gen_tokens), (name, it.id)
        if sampling is m.sampling:
            for it in items:
                x, y = rows["mapped"][it.id], want[it.id]
                assert (x.text, x.finish, x.gen_tokens, x.pass_) == (y.text, y.finish, y.gen_tokens, y.pass_), it.id
    fmt = ox.for_spec(m, a.tok)
    by_id = {it.id: it for it in items}
    scores = {n: ox.score_rows(spec, r, by_id, fmt, rules) for n, r in rows.items()}
    summary = ox.write(roots / "out", spec, items, rows, scores)
    lines = (roots / "out" / f"{spec.id}.jsonl").read_text().splitlines()
    assert len(lines) == len(items) * len(ox.ARMS)
    assert {s["n"] for s in summary.values()} == {len(items)} and len({s["acc"] for s in summary.values()}) == 1


def test_filters() -> None:
    it = replace(item(0), meta={"task": "niah_multikey_2", "length": "4096"})
    assert ox.keep(it, ["task=niah_*", "length=4096"]) and not ox.keep(it, ["length=8192"])
    assert ox.keep(it, []) and ox.keep(it, ["id=it0"])
