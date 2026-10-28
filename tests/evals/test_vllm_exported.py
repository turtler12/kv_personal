"""Exported mapped prefixes (CPU, a fake vLLM server): the export -> decode-from-files path gives the live path's rows
under the same result key and serves the same file bytes; files are deleted once decoded; a byte cap splits the export
into batches; a missing file fails loudly; the store is local only."""

from __future__ import annotations

import json

import httpx
import pytest
import torch
from h_evals_util import make_spec
from safetensors import safe_open
from test_vllm_backend_e2e import ARM, FULL, MODELS, RECV, SMAP, SRV, SpyGenerator, _run, served  # noqa: F401
from test_vllm_roundtrip import RULES, TOK, bench, rows_of  # noqa: F401
from test_vllm_server import FakeServer

from kvt import paths
from kvt.config.schema import SpeedConfig
from kvt.evals import run as R
from kvt.evals.protocol import head_ids
from kvt.gen import vllm as V
from kvt.maps import bridge
from tests.fakes.fake_adapter import FakeMlaAdapter

INDEX = "items-screen.json"


def _tensors(path, data: bytes) -> tuple[dict, dict]:  # noqa: ANN001
    path.write_bytes(data)
    with safe_open(str(path), "pt") as f:
        return dict(f.metadata() or {}), {k: f.get_tensor(k) for k in f.keys()}


def _export(out, cap: int = 0, log: list[str] | None = None) -> V.PrefixExporter:  # noqa: ANN001
    spec = make_spec()
    exp = V.PrefixExporter(out, FakeMlaAdapter.layout_only(RECV), chunk=SRV.build_chunk, index=out / INDEX, cap=cap,
                           log=(log.append if log is not None else None))
    loaded = R.Loaded(model=RECV, tok=TOK, decoder=exp.receiver, source=FULL, slot_map=SMAP, generator=exp)
    R.run_loaded(spec, ARM, loaded, models=MODELS, n=6, items="eval", shard=None, n_shards=1, speed=SpeedConfig(),
                 rules=RULES, code_commit="abc")
    return exp


def _decode(out, fake: FakeServer, ids: tuple[str, ...] | None = None):  # noqa: ANN001, ANN202
    g = SpyGenerator(SRV, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(RECV),
                     client=httpx.Client(transport=httpx.MockTransport(fake)), files=out)
    loaded = R.Loaded(model=RECV, tok=TOK, source=R._Unbuilt("map:scaled"), slot_map=R._Unbuilt("map:scaled"),  # type: ignore[arg-type]
                      generator=g)
    work = R.EvalWork(make_spec(), "eval", 6, ids=ids)
    path = R.run_works([work], ARM, loaded, models=MODELS, speed=SpeedConfig(), rules=RULES, code_commit="abc")[0]
    return g, path


def test_exported_rows_keys_and_files_equal_the_live_path(roots, bench, served, tmp_path, monkeypatch) -> None:  # noqa: ANN001, F811
    spec = make_spec()
    bridge.save_head_slots(FULL, head_ids(spec, RECV, TOK, True))
    live_fake = FakeServer()
    _, live = _run(spec, live_fake)
    live_rel = live.relative_to(paths.hot_root())

    hot = tmp_path / "hot2"   # a second hot root: the exported path writes the same result file afresh
    hot.mkdir()
    monkeypatch.setenv("KVT_HOT", str(hot))
    bridge.save_head_slots(FULL, head_ids(spec, RECV, TOK, True))
    out = tmp_path / "export"
    exp = _export(out)
    assert len(exp.built) == 2 and exp.deferred == 0 and not list(hot.glob("results/**/*.jsonl"))
    idx = json.loads((out / INDEX).read_text())
    assert sorted(idx["files"]) == [f"it{i}" for i in range(6)] and idx["deferred"] == 0
    fake = FakeServer()
    g, path = _decode(out, fake)

    assert path.relative_to(hot) == live_rel                       # the same result key and file
    a, b = rows_of(path), rows_of(live)
    assert sorted(a) == sorted(b)
    for rid in a:
        assert (a[rid].finish, a[rid].gen_ids, a[rid].text, a[rid].pred) == \
            (b[rid].finish, b[rid].gen_ids, b[rid].text, b[rid].pred), rid
    assert sorted(fake.file_bytes) == sorted(live_fake.file_bytes)
    for row, data in fake.file_bytes.items():                      # the server reads the same files
        meta, got = _tensors(tmp_path / "x.safetensors", data)
        ref_meta, want = _tensors(tmp_path / "y.safetensors", live_fake.file_bytes[row])
        assert meta == ref_meta and sorted(got) == sorted(want), row
        assert all(torch.equal(got[k], want[k]) for k in want), row
    assert all(json.loads(json.dumps(x["kv_transfer_params"]))["kvt_kv"].startswith(str(out)) for x in fake.bodies)
    assert not list(out.glob("*.safetensors")) and g.freed > 0     # every file deleted once its rows landed
    assert fake.injected == live_fake.injected > 0


def test_a_byte_cap_exports_in_batches(roots, bench, served, tmp_path) -> None:  # noqa: ANN001, F811
    bridge.save_head_slots(FULL, head_ids(make_spec(), RECV, TOK, True))
    out = tmp_path / "export"
    said: list[str] = []
    first = _export(out, cap=1, log=said)          # a lone document always fits
    assert len(first.built) == 1 and first.deferred == 1
    assert any("planned batches (one server swap each): 2" in s for s in said), said
    idx = json.loads((out / INDEX).read_text())
    assert idx["deferred"] == 1 and len(set(idx["files"].values())) == 1
    again = _export(out, cap=1)                    # resumable: the file is there, nothing else fits
    assert again.built == [] and again.deferred == 1
    _decode(out, FakeServer(), ids=tuple(idx["files"]))   # the batch's decode answers its items, deletes its file
    assert not list(out.glob("*.safetensors"))
    second = _export(out, cap=1)
    assert len(second.built) == 1 and second.deferred == 0
    assert set(json.loads((out / INDEX).read_text())["files"].values()).isdisjoint(idx["files"].values())
    _, path = _decode(out, FakeServer())
    assert len(rows_of(path)) == 7 and not list(out.glob("*.safetensors"))   # 6 first passes + it1's retry


def test_a_missing_exported_file_fails_loudly(roots, bench, served, tmp_path) -> None:  # noqa: ANN001, F811
    bridge.save_head_slots(FULL, head_ids(make_spec(), RECV, TOK, True))
    out = tmp_path / "export"
    _export(out)
    victim = sorted(out.glob("*.safetensors"))[0]
    victim.unlink()
    fake = FakeServer()
    with pytest.raises(FileNotFoundError, match="was not exported"):
        _decode(out, fake)


def test_exported_file_of_another_prefix_is_refused(roots, bench, served, tmp_path) -> None:  # noqa: ANN001, F811
    bridge.save_head_slots(FULL, head_ids(make_spec(), RECV, TOK, True))
    out = tmp_path / "export"
    _export(out)
    a, b = sorted(out.glob("*.safetensors"))
    a.write_bytes(b.read_bytes())
    with pytest.raises(ValueError, match="holds prefix"):
        _decode(out, FakeServer())


def test_the_store_is_local_and_the_largest(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from dataclasses import replace

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    with pytest.raises(ValueError, match="durable root"):
        V.export_roots(replace(SRV, export_dir=str(tmp_path / "durable" / "x")))
    assert V.export_roots(replace(SRV, export_dir=str(tmp_path / "local"))) == [tmp_path / "local"]
    free = {V.SHM_EXPORT: 10, paths.hot_only() / "vllm_export": 20}
    monkeypatch.setattr(V, "free_bytes", lambda p: free[p])
    assert V.export_dir(SRV, "k") == paths.hot_only() / "vllm_export" / SRV.name / "k"
    free[V.SHM_EXPORT] = 30
    assert V.export_dir(SRV, "k") == V.SHM_EXPORT / SRV.name / "k"
    (paths.hot_only() / "vllm_export" / SRV.name / "k").mkdir(parents=True)   # a started export stays where it is
    assert V.export_dir(SRV, "k") == paths.hot_only() / "vllm_export" / SRV.name / "k"


def test_item_of_row_ids() -> None:
    assert V.item_of("it3|first") == "it3" and V.item_of("2:it3|retry") == "it3" and V.item_of("a|b|first") == "a|b"
