"""Exported mapped prefixes on the tiny DeepSeek-V4 Flash -> Pro pair (CPU, a fake vLLM server): the source alone
writes every document's prefix file, the decode from those files gives the rows (and serves the bytes) of the
in-process build, resumes per document, deletes a file once its rows landed (keeps it while one is pending); the
refusals; the plan's export steps and the runner's server-state gate."""

from __future__ import annotations

import json
import os
import shutil
import types
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
import torch

from kvt import paths
from kvt.config.schema import BackendId, SpeedConfig, VllmServer
from kvt.evals import benches
from kvt.evals import run as R
from kvt.evals.base import ArmId, ResultRow
from kvt.evals.protocol import head_ids
from kvt.gen import vllm as V
from kvt.gen import vllm_slots as S
from kvt.maps import bridge
from kvt.models import registry
from kvt.models.base import Placement
from kvt.models.dsv4 import Dsv4Adapter
from kvt.pipeline.base import Resources, StepKey
from kvt.pipeline.dag import Node, StepSpec
from kvt.pipeline.runner import Runner
from kvt.pipeline.steps import ExportBody
from kvt.store.rowlog import read_with_shards
from kvt_vllm import code_digest
from tests.evals.h_evals_util import ChatTok, FakeBench, item, make_spec, rules_with
from tests.fixtures.tiny_models import build
from tests.models_dsv4.test_dsv4 import _stage1

CPU = Placement(devices=("cpu",))


class Tok(ChatTok):
    """The toy chat tokenizer, also as the tiny adapters' own (their RoPE self-check skips its special ids)."""

    all_special_ids = [0, 1, 2, 59, 60]


TOK = Tok(61)
RULES = rules_with(context_cap=200)
RUN_KEY = "0" * 16
PAIR = types.SimpleNamespace(name="tiny-flash__tiny-pro")
INDEX = "items-screen.json"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """(source spec, receiver spec, full receiver, Flash -> Pro stage-1 map): prompts in the toy chat format."""
    base = tmp_path_factory.mktemp("dsv4_export")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        fx = {n: build(n, base / "tiny") for n in ("dsv4_flash", "dsv4_pro")}
        chat = {"chat": "qwen3", "chat_options": {}, "seq_prefix": ()}
        src, recv = (replace(fx[n].spec, **chat) for n in ("dsv4_flash", "dsv4_pro"))
        flash, pro = Dsv4Adapter.load(src, CPU), Dsv4Adapter.load(recv, CPU)
        smap, _ = _stage1(flash, pro, base)
        yield src, recv, pro, smap


def _server(recv_name: str) -> VllmServer:
    return VllmServer(name="v4-fake", model=recv_name, port=1, devices=(0, 1, 2, 3), gpu_memory_utilization=0.92,
                      max_model_len=10_000, inflight=4, shm_gb=1.0, build_chunk=16, attempts=1)


class Fake:
    """vLLM's /v1/completions for mapped requests: checks each kv file names the request's prefix length, records its
    bytes, answers ``it1`` out of budget on its first pass (a retry follows) and everyone else "B"."""

    def __init__(self, fail: frozenset[str] = frozenset()) -> None:
        self.fail, self.bodies, self.file_bytes, self.injected = fail, [], {}, 0.0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f"vllm:external_prefix_cache_hits_total {self.injected}\n")
        body = json.loads(request.content)
        row = body["user"].split("/", 1)[1].split(":", 1)[-1]
        self.bodies.append(body)
        if row in self.fail:
            return httpx.Response(500, text="boom")
        kv = body["kv_transfer_params"]
        n = kv["kvt_n_ctx"]
        assert 0 < n < len(body["prompt"])
        self.file_bytes[row] = Path(kv["kvt_kv"]).read_bytes()
        self.injected += n
        if row == "it1|first":
            ids, finish = list(range(100, 100 + body["max_tokens"])), "length"
        else:
            ids, finish = [59, 11, 12, 60, 13, 2], "stop"
        choice = {"index": 0, "text": "", "token_ids": ids, "finish_reason": finish,
                  "stop_reason": ids[-1] if finish == "stop" else None}
        return httpx.Response(200, json={"choices": [choice], "kv_transfer_params": {
            "kvt_fills": [{"local": 0, "injected": n, "n_ctx": n}]}})


@pytest.fixture
def env(tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN001, ANN201
    src, recv, pro, smap = tiny
    srv = _server(recv.name)
    b = FakeBench(name="fakebench", task="fake", eval_items=[item(i, doc=f"d{i % 2}") for i in range(6)],
                  tasks={"task_train": [], "task_val": []})
    monkeypatch.setitem(benches.BENCHES, "fakebench", b)
    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))
    monkeypatch.setattr(registry, "load_tokenizer", lambda spec, **kw: TOK)
    box: dict[str, Fake] = {"fake": Fake()}
    monkeypatch.setattr(V.VllmGenerator, "_client",
                        staticmethod(lambda: httpx.Client(transport=httpx.MockTransport(lambda r: box["fake"](r)))))
    smap.save(paths.hot(paths.map_file_rel(PAIR.name, RUN_KEY)))
    spec = make_spec()
    bridge.save_head_slots(pro, head_ids(spec, recv, TOK, True))   # the weightless receiver's native head rows
    arm = ArmId(kind="mapped", label="map:t", model=recv.name, backend=BackendId(kind="vllm", server=srv),
                source=src.name, pair=PAIR.name, map_digest=smap.digest(), map_dtype="fp32", map_run_key=RUN_KEY)
    return types.SimpleNamespace(spec=spec, arm=arm, srv=srv, models={src.name: src, recv.name: recv}, box=box,
                                 out=tmp_path / "export")


def _serve(e, up: bool) -> None:  # noqa: ANN001
    d = V.run_dir(e.srv)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"engine": "vllm-0.32.0", "sampler": "vllm-0.32.0", "tp": "4", "gpu": "fake", "torch": "2",
           "served_model_name": e.srv.model, "connector": code_digest(), "max_model_len": str(e.srv.max_model_len),
           "vocab": "97", "model_type": "deepseek_v4", "pid": str(os.getpid() if up else 0)}
    (d / V.SERVED).write_text(json.dumps(rec))


def _run(e, loaded):  # noqa: ANN001, ANN202
    return R.run_loaded(e.spec, e.arm, loaded, models=e.models, n=6, items="eval", shard=None, n_shards=1,
                        speed=SpeedConfig(), rules=RULES, code_commit="abc")


def _in_process(e):  # noqa: ANN001, ANN202
    loaded = R.load_arm(e.spec, e.arm, PAIR, models=e.models, speed=SpeedConfig(), rules=RULES, devices=("cpu",))
    return _run(e, loaded)


def _export(e, **kw) -> S.ExportGenerator:  # noqa: ANN001, ANN003
    loaded = R.load_export(e.spec, e.arm, PAIR, models=e.models, speed=SpeedConfig(), rules=RULES, devices=("cpu",))
    gen = S.ExportGenerator(e.out, loaded.decoder, chunk=e.srv.build_chunk, requests=False, room=True, index=INDEX,
                            **kw)
    loaded.generator = gen
    _run(e, loaded)
    return gen


def _decode(e, keep: frozenset[str] = frozenset()):  # noqa: ANN001, ANN202
    loaded = R.load_arm(e.spec, e.arm, PAIR, models=e.models, speed=SpeedConfig(), rules=RULES, devices=("cpu",),
                        exported=e.out)
    assert loaded.source is not None and not isinstance(loaded.source, Dsv4Adapter)   # no source weights here
    loaded.generator.keep = keep
    return _run(e, loaded)


def _rows(path: Path) -> dict[str, dict]:
    return dict(read_with_shards(path)[1])


def _same_file(a: bytes, b: bytes) -> bool:
    """Same safetensors header (metadata, dtypes, shapes) and tensor bytes; header key order is not fixed."""
    def parts(x: bytes) -> tuple[dict, bytes]:
        n = int.from_bytes(x[:8], "little")
        return json.loads(x[8:8 + n]), x[8 + n:]

    (ha, ta), (hb, tb) = parts(a), parts(b)
    if ha.keys() != hb.keys() or ha.get("__metadata__") != hb.get("__metadata__"):
        return False
    return all(ha[k] == hb[k] or k == "__metadata__" for k in ha) and ta == tb


def _files(e) -> list[Path]:  # noqa: ANN001
    return sorted((e.out / S.KV_DIR).glob("*.safetensors"))


def test_export_then_decode_equals_the_in_process_path(env) -> None:  # noqa: ANN001
    e = env
    _serve(e, up=True)
    path = _in_process(e)
    want, served = _rows(path), dict(e.box["fake"].file_bytes)
    assert len(want) == 7 and "it1|retry" in want                    # 6 first passes + it1's retry
    path.unlink()

    _serve(e, up=False)
    gen = _export(e)
    assert len(gen.built) == 2 and len(_files(e)) == 2                 # one file per document
    data = sum(f.stat().st_size - 8 - int.from_bytes(f.read_bytes()[:8], "little") for f in _files(e))
    assert data == gen.spent                                            # the disk check's estimate: the tensor bytes
    index = json.loads((e.out / INDEX).read_text())
    assert sorted(index) == [f"it{i}" for i in range(6)] and len(set(index.values())) == 2
    assert all(S.file_extra(f)["prefix"].startswith("map:t|") for f in _files(e))

    _serve(e, up=True)
    e.box["fake"] = Fake()
    got = _rows(_decode(e))
    assert got == want                                                  # same result file, keys, rows, provenance
    assert e.box["fake"].file_bytes.keys() == served.keys()             # the server read the in-process build's file
    for row, raw in served.items():
        assert _same_file(e.box["fake"].file_bytes[row], raw), row
    assert not _files(e)                                                # every file deleted once its rows landed
    assert all(ResultRow.from_json(r).served["server"] == e.srv.name for r in got.values())


def test_export_and_decode_resume(env) -> None:  # noqa: ANN001
    e = env
    _serve(e, up=False)
    _export(e)
    first = _files(e)
    keep = {f: f.read_bytes() for f in first}
    first[0].unlink()
    (e.out / S.KV_DIR / "stale.safetensors.123.part").write_bytes(b"x")   # a killed export's unfinished file
    again = _export(e)
    assert len(again.built) == 1 and [f.name for f in _files(e)] == [f.name for f in first]
    assert not list((e.out / S.KV_DIR).glob("*.part"))
    assert _files(e)[1].read_bytes() == keep[first[1]]                 # an existing file is never rebuilt
    assert len(_export(e).built) == 0

    _serve(e, up=True)
    e.box["fake"] = Fake(fail=frozenset({"it3|first"}))                # it3 (document d1) stays pending
    rows = _rows(_decode(e))
    assert "it3|first" not in rows and len(rows) == 6
    left = _files(e)
    assert len(left) == 1                                               # d1's file kept, d0's deleted
    key = S.file_extra(left[0])["prefix"]
    e.box["fake"] = Fake()
    rows = _rows(_decode(e))
    assert len(rows) == 7 and not _files(e) and key.startswith("map:t|")
    assert [b["user"].split("/", 1)[1] for b in e.box["fake"].bodies] == ["it3|first"]   # only the pending item


def test_screen_decode_keeps_files_of_full_items(env) -> None:  # noqa: ANN001
    """A file another phase's record names for items outside this node stays after its rows land; the full decode
    (its own record covers them) deletes it."""
    from kvt.pipeline.steps import EvalBody

    e = env
    _serve(e, up=False)
    _export(e)
    index = json.loads((e.out / INDEX).read_text())
    full = {**index, "it9": index["it0"]}                               # a full-only item of document d0
    (e.out / "items-full.json").write_text(json.dumps(full))
    body = EvalBody.__new__(EvalBody)
    body.node = types.SimpleNamespace(phase="screen")                  # type: ignore[assignment]
    body.wanted = lambda: [types.SimpleNamespace(id=k) for k in index]   # type: ignore[method-assign]
    keep = body.kept(e.out)
    assert keep == {Path(index["it0"]).name}
    body.node = types.SimpleNamespace(phase="full")                    # type: ignore[assignment]
    body.wanted = lambda: [types.SimpleNamespace(id=k) for k in full]   # type: ignore[method-assign]
    assert body.kept(e.out) == frozenset()

    _serve(e, up=True)
    rows = _rows(_decode(e, keep))
    assert len(rows) == 7 and [f.name for f in _files(e)] == sorted(keep)   # d1's file deleted, d0's kept


def test_export_refuses_a_mapped_request_without_prefix(env, tmp_path: Path) -> None:  # noqa: ANN001
    from kvt.gen.base import GenRequest

    e = env
    loaded = R.load_export(e.spec, e.arm, PAIR, models=e.models, speed=SpeedConfig(), rules=RULES, devices=("cpu",))
    gen = S.ExportGenerator(tmp_path / "x", loaded.decoder, requests=False, index=INDEX)
    req = GenRequest(row_id="it0|first", prompt_ids=(1, 2, 3), messages=None, thinking=False, max_new=4,
                     sampling=None, seed=0, stop_ids=frozenset())
    with pytest.raises(ValueError, match="without its mapped prefix"):
        gen.run([req], lambda r: None, done=frozenset())


def test_refusals(env, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    e = env
    _serve(e, up=False)
    with monkeypatch.context() as mp:
        mp.setattr(S.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=10))
        with pytest.raises(RuntimeError, match="do not fit the 0.0 GB free"):
            _export(e)
    assert not _files(e)                                                # refused before anything was built
    _export(e)
    a, b = _files(e)

    _serve(e, up=True)
    shutil.copy(a, e.out / "a.bak")
    a.unlink()
    with pytest.raises(FileNotFoundError, match="was not exported"):
        _decode(e)
    shutil.copy(b, a)                                                   # another document's file under a's name
    e.box["fake"] = Fake()
    with pytest.raises(ValueError, match="holds prefix"):
        _decode(e)
    with pytest.raises(ValueError, match="layout-only"):
        V.VllmGenerator(e.srv, tok=TOK, loop=RULES.loop, files=e.out)

    body = ExportBody.__new__(ExportBody)                               # an export refuses a live server
    body.arm = lambda: e.arm                                            # type: ignore[method-assign]
    body.node = types.SimpleNamespace(key=StepKey("export", "p/map:t/e/screen"))   # type: ignore[assignment]
    with pytest.raises(V.ServerStateError, match="vllm_serve.sh stop v4-fake"):
        ExportBody.run_group([body], types.SimpleNamespace(log=print, speed=SpeedConfig()))   # type: ignore[arg-type]
    assert V.server_up(e.srv.name)
    _serve(e, up=False)
    assert not V.server_up(e.srv.name)


def test_export_done_means_a_file_per_unfinished_item(tmp_path: Path) -> None:
    d = tmp_path / "x"
    (d / "kv").mkdir(parents=True)
    body = ExportBody.__new__(ExportBody)
    body.node = types.SimpleNamespace(phase="screen")                  # type: ignore[assignment]
    body.exported = lambda: d                                           # type: ignore[method-assign]
    todo = [types.SimpleNamespace(id="a"), types.SimpleNamespace(id="b")]
    body.todo = lambda: todo                                            # type: ignore[method-assign]
    assert not body.done()                                              # no record yet
    (d / INDEX).write_text(json.dumps({"a": "kv/1.safetensors", "b": "kv/2.safetensors"}))
    (d / "kv" / "1.safetensors").write_bytes(b"")
    assert not body.done()                                              # b's file missing
    todo.pop()                                                          # b's rows landed (its file was deleted)
    assert body.done()
    (d / "kv" / "1.safetensors").unlink()
    assert not body.done()


# ------------------------------------------------------------------------------------------------- plan + runner
def test_dsv4_plan_exports_before_decoding() -> None:
    """V4-Flash does not fit beside deepseek-v4-pro-b300: every mapped eval decodes from its export step's files
    (no GPU of its own), the export loads the source alone at TP 4 with the server down."""
    from kvt.config.schema import ConfigError
    from kvt.models.placement import Gpus
    from kvt.pipeline.dag import load_context, plan, plan_lines

    root = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
    try:
        dag = plan(load_context(root / "dsv4-tok.toml", gpus=Gpus.parse("4x288")))
    except (ConfigError, FileNotFoundError, OSError) as err:
        pytest.skip(f"dsv4-tok: {type(err).__name__}")
    evals = [n for n in dag.steps.values() if n.key.kind == "eval" and str(n.spec.args.get("arm")).startswith("map:")]
    exports = {n.key: n for n in dag.steps.values() if n.key.kind == "export"}
    assert evals and len(exports) == len(evals)
    for n in evals:
        assert n.spec.args["prefixes"] == "exported" and n.res.gpus == 0, n.key
        exp = StepKey("export", n.key.name)
        assert exp in n.deps and exp in exports
        x = exports[exp]
        assert x.spec.args["server_down"] == "deepseek-v4-pro-b300" and x.res.tp == 4 and x.res.gpus == 4
        assert "prefixes" not in x.spec.args and {d for d in x.deps if d.kind == "fit"} <= set(n.deps)
        assert StepKey("weights", "deepseek-v4-flash") in x.deps and StepKey("weights", "deepseek-v4-flash") \
            not in n.deps                                                # the decode loads no source
    text = "\n".join(plan_lines(dag))
    assert "[deepseek-v4-pro-b300 DOWN]" in text and "[deepseek-v4-pro-b300 up]" in text
    assert "EXPORTED" in text and "run with deepseek-v4-pro-b300 DOWN" in text
    assert not [i for i in dag.errors() if "beside" in i.where]


def test_runner_holds_steps_for_their_server_state() -> None:
    """Exports wait while their server is up, decodes (and natives) on a server while it is down; other steps run."""
    def node(kind: str, name: str, **args: object) -> Node:
        spec = StepSpec(kind=kind, phase="screen", out=name, extent={}, args=args)   # type: ignore[arg-type]
        return Node(key=StepKey(kind, name), deps=(), phase="screen", spec=spec,
                    res=Resources(gpus=0, cpu_threads=2, host_ram_gb=4.0), label=name)   # type: ignore[arg-type]

    exp = node("export", "p/m/e/screen", backend="vllm:s", server_down="s")
    dec = node("eval", "p/m/e/screen", backend="vllm:s", prefixes="exported")
    nat = node("native", "r/vllm:s/native/e/eval/screen", backend="vllm:s")
    src = node("eval", "p/m2/e/screen", backend="vllm:s", source_backend="vllm:t")
    loc = node("eval", "p/m3/e/screen")
    nodes = [exp, dec, nat, src, loc]
    r = Runner.__new__(Runner)
    r.dag = types.SimpleNamespace(steps={n.key: n for n in nodes})   # type: ignore[assignment]
    r.server_waits, r.children, events = {}, {}, []
    r.event = lambda k, name, detail=None: events.append((k, name))  # type: ignore[method-assign]
    up = {"s": False, "t": True}
    r.server_probe = lambda name: up[name]
    keys = [n.key for n in nodes]
    assert r._server_ready(keys) == [exp.key, loc.key]
    assert "keep it DOWN until they finish" in r.server_waits[dec.key]   # the ready export launches this tick
    assert r._server_ready(keys) == [exp.key, loc.key] and len(events) == 3   # one event per newly held step
    up["s"] = True
    assert r._server_ready(keys) == [dec.key, nat.key, src.key, loc.key]
    assert "keep it UP until they finish" in r.server_waits[exp.key]     # the ready decodes launch this tick
    up["t"] = False
    assert src.key not in r._server_ready(keys)
    up["t"] = True

    # never ask for the other state while steps that need this one run (or launch this tick)
    child = types.SimpleNamespace(key=StepKey("export", "p/m/e2/screen"), batch=[exp.key])
    nodes.append(node("export", "p/m/e2/screen", backend="vllm:s", server_down="s"))
    r.dag.steps[nodes[-1].key] = nodes[-1]
    r.children = {child.key: child}   # type: ignore[assignment]
    up["s"] = False
    assert r._server_ready([dec.key, loc.key]) == [loc.key]
    assert "keep it DOWN until they finish" in r.server_waits[dec.key] and "start" not in r.server_waits[dec.key]
    r.children = {}   # type: ignore[assignment]
    assert r._server_ready([dec.key, exp.key]) == [exp.key]                # exp launches this tick
    assert "keep it DOWN" in r.server_waits[dec.key]
    assert r._server_ready([dec.key]) == [] and "scripts/vllm_serve.sh start s" in r.server_waits[dec.key]
    up["s"] = True
    r.children = {dec.key: types.SimpleNamespace(key=dec.key, batch=[])}   # type: ignore[assignment]
    assert r._server_ready([exp.key]) == [] and "keep it UP until they finish" in r.server_waits[exp.key]
    r.children = {}   # type: ignore[assignment]
    assert r._server_ready([exp.key]) == [] and "scripts/vllm_serve.sh stop s" in r.server_waits[exp.key]
    r.server_probe = None
    assert r._server_ready(keys) == keys
