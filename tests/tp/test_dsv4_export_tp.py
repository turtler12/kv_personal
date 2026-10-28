"""A vLLM export step under tensor parallelism on the CPU (gloo, 2 spawned ranks): the tiny V4-Flash source sharded
(fp32) over the ranks feeding the unsharded Flash -> Pro map writes, on rank 0 only, the same prefix files (names,
metadata, tensors within one bf16 rounding) and item record as the TP1 export."""

from __future__ import annotations

import json
import types
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn

THREADS = 4
TOL = 8e-3   # an fp32 source: TP vs TP1 differ by reduction order, then one bf16 rounding of the file's rows
INDEX = "items-screen.json"
RUN_KEY = "0" * 16
PAIR = types.SimpleNamespace(name="tiny-flash__tiny-pro")


def _env(base: Path):  # noqa: ANN202
    """(spec, arm, models, server, rules) of the export, with the toy bench + tokenizer patched in (any process)."""
    from kvt.config.schema import BackendId, VllmServer
    from kvt.evals import benches
    from kvt.evals.base import ArmId
    from kvt.maps.artifact import SlotMap
    from kvt.models import registry
    from kvt import paths
    from tests.evals.h_evals_util import FakeBench, item, make_spec, rules_with
    from tests.fixtures.tiny_models import build
    from tests.models_dsv4.test_dsv4_export import TOK

    chat = {"chat": "qwen3", "chat_options": {}, "seq_prefix": ()}
    src, recv = (replace(build(n, base / "tiny").spec, **chat) for n in ("dsv4_flash", "dsv4_pro"))
    benches.BENCHES["fakebench"] = FakeBench(name="fakebench", task="fake", tasks={"task_train": [], "task_val": []},
                                             eval_items=[item(i, doc=f"d{i % 2}") for i in range(6)])
    registry.load_tokenizer = lambda spec, **kw: TOK   # type: ignore[assignment]
    srv = VllmServer(name="v4-fake", model=recv.name, port=1, devices=(0, 1, 2, 3), gpu_memory_utilization=0.92,
                     max_model_len=10_000, inflight=4, shm_gb=1.0, build_chunk=16, attempts=1)
    digest = SlotMap.load(paths.hot(paths.map_file_rel(PAIR.name, RUN_KEY))).digest()
    arm = ArmId(kind="mapped", label="map:t", model=recv.name, backend=BackendId(kind="vllm", server=srv),
                source=src.name, pair=PAIR.name, map_digest=digest, map_dtype="fp32", map_run_key=RUN_KEY)
    return make_spec(), arm, {src.name: src, recv.name: recv}, srv, rules_with(context_cap=200)


def _export(base: Path, out: Path, devices: tuple[str, ...] | None) -> dict:
    """Export the toy eval's prefixes to ``out``; ``devices`` None: this rank's TP layout."""
    from kvt.config.schema import SpeedConfig
    from kvt.dist import tp
    from kvt.evals import run as R
    from kvt.gen.vllm import PrefixExporter

    spec, arm, models, srv, rules = _env(base)
    loaded = R.load_export(spec, arm, PAIR, models=models, speed=SpeedConfig(), rules=rules, devices=devices)
    loaded.source.model.float()   # fp32, as tests/tp/test_dsv4_tp.py: bf16 TP noise compounds over layers + routing
    gen = PrefixExporter(out, loaded.decoder, chunk=srv.build_chunk, index=out / INDEX, write=tp.is_main)
    loaded.generator = gen
    R.run_loaded(spec, arm, loaded, models=models, n=6, items="eval", shard=None, n_shards=1, speed=SpeedConfig(),
                 rules=rules, code_commit="abc")
    return {"built": list(gen.built), "tp": getattr(loaded.source, "tp", None) is not None}


def _rank(rank: int, base: str, out: str) -> dict:
    import os

    os.environ["KVT_HOT"], os.environ["KVT_DURABLE"] = f"{base}/hot", f"{base}/durable"
    return _export(Path(base), Path(out), None)


def _tensors(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors import safe_open

    with safe_open(str(path), "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, dict(f.metadata() or {})


def test_tp_export_equals_tp1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import paths
    from kvt.models.base import Placement
    from kvt.models.dsv4 import Dsv4Adapter
    from tests.fixtures.tiny_models import build
    from kvt.evals.protocol import head_ids
    from kvt.maps import bridge
    from tests.evals.h_evals_util import make_spec
    from tests.models_dsv4.test_dsv4 import _stage1
    from tests.models_dsv4.test_dsv4_export import TOK

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    cpu = Placement(devices=("cpu",))
    chat = {"chat": "qwen3", "chat_options": {}, "seq_prefix": ()}
    flash, pro = (Dsv4Adapter.load(replace(build(n, tmp_path / "tiny").spec, **chat), cpu)
                  for n in ("dsv4_flash", "dsv4_pro"))
    smap, _ = _stage1(flash, pro, tmp_path)
    smap.save(paths.hot(paths.map_file_rel(PAIR.name, RUN_KEY)))
    bridge.save_head_slots(pro, head_ids(make_spec(), pro.spec, TOK, True))   # the weightless receiver's head rows
    del flash, pro

    from kvt.evals import benches
    from kvt.models import registry

    monkeypatch.setattr(registry, "load_tokenizer", registry.load_tokenizer)   # _env patches both in this process
    monkeypatch.setitem(benches.BENCHES, "fakebench", None)
    ref = _export(tmp_path, tmp_path / "tp1", ("cpu",))
    got = spawn(_rank, 2, "gloo", str(tmp_path), str(tmp_path / "tp2"), threads=THREADS)
    assert all(g["tp"] for g in got)                                     # the source really sharded
    assert all(g["built"] == ref["built"] for g in got) and len(ref["built"]) == 2
    assert json.loads((tmp_path / "tp2" / INDEX).read_text()) == json.loads((tmp_path / "tp1" / INDEX).read_text())
    want = sorted((tmp_path / "tp1").glob("*.safetensors"))
    have = sorted(f for f in (tmp_path / "tp2").glob("*") if f.name != INDEX)
    assert [f.name for f in have] == [f.name for f in want]              # rank 0 alone wrote, nothing left over
    for a, b in zip(want, have, strict=True):
        ta, ma = _tensors(a)
        tb, mb = _tensors(b)
        assert ma == mb and ta.keys() == tb.keys(), a.name
        for k, t in ta.items():
            u = tb[k]
            assert t.dtype == u.dtype and t.shape == u.shape, k
            if t.is_floating_point() and t.numel():
                err = float((u.float() - t.float()).abs().max() / t.float().abs().max().clamp_min(1e-12))
                assert err <= TOL, (a.name, k, err)
            else:
                assert torch.equal(t, u), k
