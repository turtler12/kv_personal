"""VllmGenerator against a fake vLLM OpenAI server (CPU, httpx MockTransport): the same rows as the export ->
scripted decode -> ingest path (follow-ups, loop cuts, budgets), request bodies = the batch driver's sampling, mapped
prefix files built by a layout-only receiver, served from the same file to retries, deleted when their rows finish,
within the /dev/shm cap; errors stay pending; too-long prompts and a stale server are refused; TP ranks build the same
prefixes and see the same results."""

from __future__ import annotations

import json
import threading
import time
import types
from pathlib import Path

import httpx
import pytest
import torch
from test_vllm_roundtrip import ARM, MODEL, RULES, SERVED, TOK, bench, decoded, rows_of, run, script  # noqa: F401

from kvt.config.schema import VllmServer
from kvt.evals.arms import MappedPrefix
from kvt.gen import vllm as V
from kvt.gen.base import GenRequest
from kvt.gen.vllm_slots import ExportGenerator, ReplayGenerator
from kvt.maps import bridge
from kvt_vllm import code_digest
from kvt_vllm import layout as L
from kvt_vllm.decode import sampling_kw
from tests.fakes.fake_adapter import FakeConfig, FakeMlaAdapter

SRV = VllmServer(name="fake-srv", model=MODEL.name, port=1, devices=(0,), gpu_memory_utilization=0.5,
                 max_model_len=10_000, inflight=4, shm_gb=1.0, build_chunk=4096, attempts=4)


@pytest.fixture
def served(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))
    d = V.run_dir(SRV)
    d.mkdir(parents=True)
    rec = {"engine": "vllm-0.32.0", "sampler": "vllm-0.32.0", "tp": "1", "gpu": "fake", "torch": "2",
           "served_model_name": SRV.model, "connector": code_digest(), "max_model_len": str(SRV.max_model_len),
           "vocab": "64", "model_type": "glm_moe_dsa", "devices": "0", "gpu_memory_utilization": "0.5", "pid": "0"}
    (d / V.SERVED).write_text(json.dumps(rec))
    return rec


class FakeServer:
    """vLLM's /v1/completions as ``script`` decodes (budget-long without a stop, the stop id in token_ids); checks
    each kv file as the connector would and reports the fill."""

    def __init__(self, fail: frozenset[str] = frozenset(), delay: float = 0.0, counts: float = 1.0) -> None:
        self.delay = delay
        self.counts = counts          # the fraction of each injected prefix its counter records (1: all of it)
        self.injected = 0.0           # vllm:external_prefix_cache_hits_total
        self.metrics_reads = 0
        self.bodies: list[dict] = []
        self.files_seen: list[int] = []
        self.kv_of: dict[str, str] = {}
        self.file_bytes: dict[str, bytes] = {}
        self.fail = fail
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/metrics":
            with self.lock:
                self.metrics_reads += 1
                return httpx.Response(200, text="# HELP vllm:external_prefix_cache_hits_total ...\n"
                                      f'vllm:external_prefix_cache_hits_total{{engine="0",model_name="m"}} '
                                      f"{self.injected}\nvllm:prompt_tokens_total 9.0\n")
        time.sleep(self.delay)
        body = json.loads(request.content)
        row = body["user"].split("/", 1)[1].split(":", 1)[-1]
        with self.lock:
            self.bodies.append(body)
        if row in self.fail:
            return httpx.Response(500, text="boom")
        kv = body.get("kv_transfer_params")
        params = None
        if kv is not None:
            f = L.KvFile(kv["kvt_kv"])
            assert f.meta.n_ctx == kv["kvt_n_ctx"] < len(body["prompt"])
            with self.lock:
                self.files_seen.append(len(list(Path(kv["kvt_kv"]).parent.glob("*.safetensors"))))
                self.kv_of[row] = kv["kvt_kv"]
                self.file_bytes[row] = Path(kv["kvt_kv"]).read_bytes()
            params = {"kvt_fills": [{"local": 0, "injected": kv["kvt_n_ctx"], "n_ctx": kv["kvt_n_ctx"]}]}
            with self.lock:
                self.injected += self.counts * kv["kvt_n_ctx"]
        ids, _, finish = script(types.SimpleNamespace(row_id=row, max_new=body["max_tokens"]))
        ids = list(ids)
        if finish == "length":
            ids = (ids * 8)[:body["max_tokens"]]
        choice = {"index": 0, "text": "", "token_ids": ids, "finish_reason": finish,
                  "stop_reason": ids[-1] if finish == "stop" else None}
        return httpx.Response(200, json={"choices": [choice], "kv_transfer_params": params,
                                         "usage": {"prompt_tokens": len(body["prompt"])}})


def gen_for(fake: FakeServer, **kw) -> V.VllmGenerator:  # noqa: ANN003
    g = V.VllmGenerator(SRV, tok=TOK, loop=RULES.loop, client=httpx.Client(transport=httpx.MockTransport(fake)), **kw)
    g.sleep = lambda s: None
    return g


def test_rows_equal_the_export_ingest_path(roots, bench, served, tmp_path) -> None:  # noqa: ANN001, F811
    from h_evals_util import make_spec
    from test_vllm_roundtrip import fake_vllm

    spec = make_spec()
    d = tmp_path / "x"
    for _ in range(3):                        # export -> scripted decode -> ingest until nothing is left
        ex = ExportGenerator(d, None)
        run(spec, ex)
        if not ex.exported:
            break
        fake_vllm(d)
        old_path = run(spec, ReplayGenerator(d, TOK, RULES.loop))
    old = rows_of(old_path)
    old_path.unlink()
    fake = FakeServer()
    g = gen_for(fake)
    path = run(spec, g)
    assert path == old_path                   # same result file: the backend never enters the key
    new = rows_of(path)
    assert sorted(new) == sorted(old) and "it1|retry" in new           # the follow-up ran in the same call
    for rid, r in new.items():
        assert r.sampler == "vllm-0.32.0" and r.served["engine"] == "vllm-0.32.0" and r.served["server"] == SRV.name
        a, b = r.to_json(), old[rid].to_json()
        a.pop("served"), b.pop("served")
        assert a == b, rid
    assert new["it2|first"].looped and new["it2|first"].gen_tokens <= 16          # loop cut at the check boundary
    q = next(b for b in fake.bodies if b["user"].endswith("it0|first"))
    line = {"sampling": {"temperature": MODEL.sampling.think.temperature, "top_p": MODEL.sampling.think.top_p,
                         "top_k": MODEL.sampling.think.top_k, "min_p": MODEL.sampling.think.min_p,
                         "presence_penalty": MODEL.sampling.think.presence_penalty},
            "seed": q["seed"], "max_new": 16, "stop_ids": q["stop_token_ids"]}
    for k, v in sampling_kw(line, 64).items():
        assert q[k] == v, k
    assert q["prompt"] and q["return_token_ids"] and "kv_transfer_params" not in q and q["model"] == MODEL.name


def _mapped_reqs(full, n_docs: int = 3) -> list[GenRequest]:  # noqa: ANN001
    sm = _scaled(full)
    g = torch.Generator().manual_seed(4)
    out = []
    for d in range(n_docs):
        doc = torch.randint(4, 60, (12,), generator=g).tolist()
        head = doc[:2]
        p = MappedPrefix(key=f"map|doc{d}", ids=tuple(doc), source=full, slot_map=sm, map_dtype="fp32",
                         head=tuple(head))
        for q in range(2):
            row = f"it{2 * d + q + 3}|first" if not (d == 0 and q == 0) else "it1|first"   # it1 needs a retry
            out.append(GenRequest(row_id=row, prompt_ids=(*doc, 7, 8 + q), messages=None, thinking=True, max_new=16,
                                  sampling=None, seed=d * 10 + q, stop_ids=frozenset({2}), prefix=p, stop_loops=True))
    return out


def _scaled(a):  # noqa: ANN001, ANN202
    from kvt.maps.artifact import SlotLayerMap, SlotMap

    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=0.9 * torch.eye(s.width), x_mean=None, y_mean=None)
              for s in a.cache.slots for t in s.layers]
    return SlotMap(source=a.spec.identity(), receiver=a.spec.identity(), n_target_layers=a.cache.n_layers,
                   layers=tuple(layers), meta={})


def test_mapped_prefixes_built_capped_reused_and_deleted(roots, served, tmp_path) -> None:  # noqa: ANN001
    full = FakeMlaAdapter.build(FakeConfig(family="mla_dsa"))
    light = FakeMlaAdapter.layout_only(full.spec)
    reqs = _mapped_reqs(full)
    for r in reqs:
        bridge.save_head_slots(full, r.prefix.head)
    fake = FakeServer()
    small = VllmServer(**{**SRV.__dict__, "shm_gb": 1e-12})   # room for one document at a time
    g = V.VllmGenerator(small, tok=TOK, loop=RULES.loop, receiver=light,
                        client=httpx.Client(transport=httpx.MockTransport(fake)))
    got: list = []

    def sink(res):  # noqa: ANN001, ANN202
        got.append(res)
        if res.row_id == "it1|first":
            first = next(r for r in reqs if r.row_id == "it1|first")
            return [GenRequest(**{**first.__dict__, "row_id": "it1|retry", "max_new": 48, "seed": 99})]
        return None

    g.run(reqs, sink, done=frozenset())
    assert sorted(r.row_id for r in got) == sorted([r.row_id for r in reqs] + ["it1|retry"])
    assert all(r.finish in ("stop", "length") and r.error is None for r in got)
    assert g.built == ["map|doc0", "map|doc1", "map|doc2"]
    assert max(fake.files_seen) == 1                                   # the cap: one file at a time
    assert fake.kv_of["it1|retry"] == fake.kv_of["it1|first"]          # the retry reads the same file
    assert not list((V.run_dir(small) / "kv").glob("*/*.safetensors"))   # every file deleted
    # the file the server read is the full-weight receiver's export of the prefix, byte for byte
    b = next(b for b in fake.bodies if b["user"].endswith("it5|first"))
    assert b["kv_transfer_params"]["kvt_n_ctx"] == 12 and b["kv_transfer_params"]["kvt_row"] == b["user"]
    r5 = next(r for r in reqs if r.row_id == "it5|first")
    with torch.inference_mode():
        rows = full.cache_rows(r5.prefix.build(full, small.build_chunk), 12)
    ref = tmp_path / "ref.safetensors"
    g.plugin.save(ref, rows, extra={"prefix": r5.prefix.key, "revision": str(full.spec.revision)})
    served_file = tmp_path / "served.safetensors"
    served_file.write_bytes(fake.file_bytes["it5|first"])
    from safetensors import safe_open
    with safe_open(str(ref), "pt") as a_, safe_open(str(served_file), "pt") as b_:
        assert a_.metadata() == b_.metadata(), (a_.metadata(), b_.metadata())
        assert sorted(a_.keys()) == sorted(b_.keys())
        for k in a_.keys():
            assert torch.equal(a_.get_tensor(k), b_.get_tensor(k)), k
    again = gen_for(FakeServer())
    with pytest.raises(ValueError, match="max_model_len"):
        again.run([GenRequest(**{**reqs[0].__dict__, "max_new": SRV.max_model_len})], sink, done=frozenset())


def test_http_errors_stay_pending(roots, served) -> None:  # noqa: ANN001
    fake = FakeServer(fail=frozenset({"r1|first"}))
    g = gen_for(fake)
    got = []
    reqs = [GenRequest(row_id=f"r{i}|first", prompt_ids=(5, 6, 7), messages=None, thinking=False, max_new=8,
                       sampling=None, seed=i, stop_ids=frozenset({2}), stop_loops=True) for i in range(3)]
    g.run(reqs, lambda r: got.append(r), done=frozenset({"r2|first"}))
    by = {r.row_id: r for r in got}
    assert set(by) == {"r0|first", "r1|first"} and by["r1|first"].finish == "error" and "500" in by["r1|first"].error
    assert sum(b["user"].endswith("r1|first") for b in fake.bodies) == SRV.attempts


def test_stale_server_is_refused(roots, served, tmp_path) -> None:  # noqa: ANN001
    path = V.run_dir(SRV) / V.SERVED
    path.write_text(json.dumps({**served, "connector": "0" * 16}))
    g = gen_for(FakeServer())
    req = GenRequest(row_id="a|first", prompt_ids=(5, 6), messages=None, thinking=False, max_new=4, sampling=None,
                     seed=0, stop_ids=frozenset({2}))
    with pytest.raises(V.ServerMismatch, match="restart"):
        g.run([req], lambda r: None, done=frozenset())
    path.write_text(json.dumps({**served, "max_model_len": "5"}))
    with pytest.raises(V.ServerMismatch, match="max_model_len"):
        gen_for(FakeServer()).run([req], lambda r: None, done=frozenset())


def test_engine_args_reach_the_server_and_are_checked(roots, served, tmp_path) -> None:  # noqa: ANN001
    import dataclasses

    from kvt_vllm import serve

    srv = dataclasses.replace(SRV, engine_args=("--enable-expert-parallel", "--moe-backend", "triton"))
    path = V.run_dir(srv) / V.SERVED
    path.write_text(json.dumps(served))   # a server started before engine_args: none
    V.connect(SRV, httpx.Client(transport=httpx.MockTransport(FakeServer())), sleep=lambda _t: None)
    with pytest.raises(V.ServerMismatch, match="engine_args"):
        V.connect(srv, httpx.Client(transport=httpx.MockTransport(FakeServer())), sleep=lambda _t: None)
    a = types.SimpleNamespace(vllm="vllm", model="m", tokenizer="t", name="n", host="h", port=1, tp=1, gpu_mem=0.5,
                              max_model_len=8, max_num_seqs=0, run_dir=str(tmp_path),
                              engine_args=json.dumps(list(srv.engine_args)))
    assert serve.command(a)[-3:] == list(srv.engine_args)
    for bad in (["--kv-cache-dtype", "fp8"], ["--enable-prefix-caching"], ["--seed=1"]):
        with pytest.raises(SystemExit, match="pins"):
            serve.command(types.SimpleNamespace(**{**vars(a), "engine_args": json.dumps(bad)}))


def test_dsv4_servers_load_the_worker_extension(tmp_path) -> None:  # noqa: ANN001
    from kvt_vllm import serve

    def cmd(model_type: str) -> list[str]:
        m = tmp_path / model_type
        m.mkdir()
        (m / "config.json").write_text(json.dumps({"model_type": model_type}))
        return serve.command(types.SimpleNamespace(vllm="vllm", model=str(m), tokenizer="t", name="n", host="h",
                                                   port=1, tp=1, gpu_mem=0.5, max_model_len=8, max_num_seqs=0,
                                                   run_dir=str(tmp_path), engine_args="[]"))

    c = cmd("deepseek_v4")
    assert c[c.index("--worker-extension-cls") + 1] == "kvt_vllm.worker_ext.KvtWorkerExtension"
    assert "--worker-extension-cls" not in cmd("qwen3")
    with pytest.raises(SystemExit, match="pins"):
        serve.command(types.SimpleNamespace(vllm="vllm", model=str(tmp_path / "deepseek_v4"), tokenizer="t",
                                            name="n", host="h", port=1, tp=1, gpu_mem=0.5, max_model_len=8,
                                            max_num_seqs=0, run_dir=str(tmp_path),
                                            engine_args='["--worker-extension-cls", "x.Y"]'))

def test_tp_ranks_build_alike_and_see_rank0_rows(roots, served, tmp_path) -> None:  # noqa: ANN001
    """Writer and non-writer ranks build the same documents in the same order (never reading the directory back,
    a stale file there changes nothing), and every rank's sink sees rank 0's results in rank 0's order."""
    box: dict[str, object] = {}
    ready = threading.Event()

    def agree(obj):  # noqa: ANN001, ANN202 - rank 0's object on every rank
        if obj is not None:
            box["v"] = obj
            ready.set()
            return obj
        ready.wait(60)
        return box["v"]

    adapters = [FakeMlaAdapter.build(FakeConfig(family="mla_dsa")) for _ in range(2)]
    for a in adapters:
        for r in _mapped_reqs(a):
            bridge.save_head_slots(a, r.prefix.head)
    stale = V.run_dir(SRV) / "kv" / "stale"
    stale.mkdir(parents=True)
    (stale / "x.safetensors").write_bytes(b"old")
    small = VllmServer(**{**SRV.__dict__, "shm_gb": 1e-12})
    gens = [V.VllmGenerator(small, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(a.spec),
                            client=httpx.Client(transport=httpx.MockTransport(FakeServer())) if main else None,
                            is_main=main, agree=agree) for a, main in zip(adapters, (True, False), strict=True)]
    seen: list[list[str]] = [[], []]

    def rank(i: int) -> None:
        def sink(res):  # noqa: ANN001, ANN202
            seen[i].append((res.row_id, res.ids))
            if res.row_id == "it1|first":
                first = next(r for r in _mapped_reqs(adapters[i]) if r.row_id == "it1|first")
                return [GenRequest(**{**first.__dict__, "row_id": "it1|retry", "max_new": 48, "seed": 99})]
            return None
        gens[i].run(_mapped_reqs(adapters[i]), sink, done=frozenset())

    t = threading.Thread(target=rank, args=(1,))
    t.start()
    rank(0)
    t.join(60)
    assert gens[0].built == gens[1].built == ["map|doc0", "map|doc1", "map|doc2"]
    assert seen[0] == seen[1] and len(seen[0]) == 7
    assert (stale / "x.safetensors").read_bytes() == b"old"            # nobody reads or rewrites another run's files


def test_producer_decisions_ignore_disk_state(tmp_path) -> None:
    """The producer's build order and room accounting are pure functions of the requests (estimated bytes), the same
    whether this rank writes or not and whatever the directory holds."""
    receiver = types.SimpleNamespace(cache=types.SimpleNamespace(bytes_per_token=lambda: 10),
                                     spec=types.SimpleNamespace(revision="r"))

    def req(row: str, key: str) -> GenRequest:
        return GenRequest(row_id=row, prompt_ids=(1, 2, 3, 4, 5, 6, 7), messages=None, thinking=False, max_new=4,
                          sampling=None, seed=0, stop_ids=frozenset({2}),
                          prefix=types.SimpleNamespace(key=key, length=5))

    reqs = [req("a1", "A"), req("b1", "B"), req("a2", "A"), req("c1", "C")]
    logs = {}
    for write in (True, False):
        out = tmp_path / str(write)
        out.mkdir()
        p = V.PrefixProducer(receiver, out, cap=120, chunk=None, write=write,   # type: ignore[arg-type]
                             plugin=types.SimpleNamespace(file_bytes=lambda rec, n: n * rec.cache.bytes_per_token()))
        p._make = lambda d: None                                            # type: ignore[method-assign]
        (out / p.name("B")).write_bytes(b"stale")
        docs = p.docs(reqs)
        assert [d.key for d in docs] == ["A", "B", "C"] and [len(d.reqs) for d in docs] == [2, 1, 1]
        for d in docs:          # the writer would wait for room before C (cap 120 < 3 x 50) until A / B release
            p.build(d)
            p.release(d)
        logs[write] = (p.built, [d.est for d in docs])
    assert logs[True] == logs[False] == (["A", "B", "C"], [50, 50, 50])


def test_waiting_ranks_get_heartbeats_until_rank0_rows(roots, served) -> None:  # noqa: ANN001
    """While rank 0 still decodes after every prefix is built, the other ranks get "still decoding" broadcasts (so
    no collective outlives its timeout), then the same rows; heartbeats come only after the builds."""
    chan: list[object] = []
    cond = threading.Condition()

    def agree(obj):  # noqa: ANN001, ANN202 - an ordered broadcast: rank 0 sends, the other rank reads in order
        with cond:
            if obj is not None:
                chan.append(obj)
                cond.notify_all()
                return obj
            got = len([x for x in seen_msgs])
            cond.wait_for(lambda: len(chan) > got, timeout=60)
            seen_msgs.append(chan[got])
            return chan[got]

    seen_msgs: list[object] = []
    adapters = [FakeMlaAdapter.build(FakeConfig(family="mla_dsa")) for _ in range(2)]
    for a in adapters:
        for r in _mapped_reqs(a):
            bridge.save_head_slots(a, r.prefix.head)
    gens = [V.VllmGenerator(SRV, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(a.spec),
                            client=httpx.Client(transport=httpx.MockTransport(FakeServer(delay=0.05))) if main else None,
                            is_main=main, agree=agree) for a, main in zip(adapters, (True, False), strict=True)]
    for g in gens:
        g.beat_s = 0.0
    seen: list[list] = [[], []]

    def rank(i: int) -> None:
        gens[i].run(_mapped_reqs(adapters[i]), lambda res: seen[i].append((res.row_id, res.ids)), done=frozenset())

    t = threading.Thread(target=rank, args=(1,))
    t.start()
    rank(0)
    t.join(60)
    assert seen[0] == seen[1] and seen[0]
    assert V.WAITING in chan and chan[-1] != V.WAITING                  # beats, then rank 0's rows


def test_mapped_arm_refuses_requests_without_their_prefix(roots, served) -> None:  # noqa: ANN001
    """A mapped arm's generator never sends a prefix-less request (vLLM would decode it natively under the map key)."""
    full = FakeMlaAdapter.build(FakeConfig(family="mla_dsa"))
    g = V.VllmGenerator(SRV, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(full.spec),
                        client=httpx.Client(transport=httpx.MockTransport(FakeServer())))
    bare = GenRequest(row_id="it9|first", prompt_ids=(5, 6, 7), messages=None, thinking=False, max_new=8,
                      sampling=None, seed=0, stop_ids=frozenset({2}))
    with pytest.raises(ValueError, match="without its mapped prefix"):
        g.run([bare], lambda res: None, done=frozenset())


PER_TOKEN = types.SimpleNamespace(file_bytes=lambda rec, n: n * rec.cache.bytes_per_token())


def test_two_evals_build_round_robin_and_keep_their_rows(roots, served) -> None:  # noqa: ANN001
    """Documents of two evals of one stream (row tags 0: / 1:) build alternately, each eval's order kept (no eval
    waits for another's builds); every row comes back once, each file written before its request is sent."""
    full = FakeMlaAdapter.build(FakeConfig(family="mla_dsa"))
    base = _mapped_reqs(full)
    for r in base:
        bridge.save_head_slots(full, r.prefix.head)
    reqs = []
    for tag in ("0:", "1:"):   # the second eval: other documents (keys) with the same tokens
        for r in base:
            p = r.prefix if tag == "0:" else MappedPrefix(**{**r.prefix.__dict__, "key": "e1|" + r.prefix.key})
            reqs.append(GenRequest(**{**r.__dict__, "row_id": tag + r.row_id, "prefix": p}))
    fake = FakeServer()
    g = V.VllmGenerator(SRV, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(full.spec),
                        client=httpx.Client(transport=httpx.MockTransport(fake)))
    got: list = []
    g.run(reqs, lambda res: got.append(res.row_id), done=frozenset())
    assert sorted(got) == sorted(r.row_id for r in reqs)
    assert g.built == ["map|doc0", "e1|map|doc0", "map|doc1", "e1|map|doc1", "map|doc2", "e1|map|doc2"]
    one = V.PrefixProducer(None, Path("."), cap=1, chunk=None)
    assert [d.key for d in V.interleave(one.docs(base))] == [d.key for d in one.docs(base)]   # one eval: as given


def test_dead_runs_prefix_dirs_are_swept_and_live_ones_count(tmp_path) -> None:
    """A killed run's ``<pid>-<hex>`` directory is deleted at the next run; live runs' files count against the
    shared cap; other names are never touched."""
    kv = tmp_path / "kv"
    for name, size in (("111-0000aaaa", 5), ("222-0000bbbb", 7), ("stale", 3), ("333-0000cccc", 11)):
        (kv / name).mkdir(parents=True)
        (kv / name / "x.safetensors").write_bytes(b"x" * size)
    gone = V.sweep(kv, alive=lambda pid, since: pid != "111")
    assert [d.name for d in gone] == ["111-0000aaaa"] and sorted(p.name for p in kv.iterdir()) == [
        "222-0000bbbb", "333-0000cccc", "stale"]
    assert V.held_elsewhere(kv / "333-0000cccc", alive=lambda pid, since: True) == 7
    assert V.held_elsewhere(kv / "333-0000cccc", alive=lambda pid, since: pid != "222") == 0   # died after the sweep


def test_room_counts_other_runs_but_a_lone_document_builds(tmp_path) -> None:
    """With other runs holding the whole cap, the first document still builds; the next waits for its release."""
    receiver = types.SimpleNamespace(cache=types.SimpleNamespace(bytes_per_token=lambda: 10),
                                     spec=types.SimpleNamespace(revision="r"))
    p = V.PrefixProducer(receiver, tmp_path, cap=100, chunk=None, others=lambda: 100,   # type: ignore[arg-type]
                         plugin=PER_TOKEN)
    p._make = lambda d: None                                            # type: ignore[method-assign]
    reqs = [GenRequest(row_id=k, prompt_ids=(1, 2, 3, 4, 5, 6, 7), messages=None, thinking=False, max_new=4,
                       sampling=None, seed=0, stop_ids=frozenset({2}), prefix=types.SimpleNamespace(key=k, length=5))
            for k in ("A", "B")]
    a, b = p.docs(reqs)
    p.build(a)
    t = threading.Thread(target=p.build, args=(b,))
    t.start()
    t.join(0.3)
    assert t.is_alive() and p.built == ["A"]
    p.release(a)
    t.join(10)
    assert not t.is_alive() and p.built == ["A", "B"]


def _toy(keys: str, length: int = 5) -> list[GenRequest]:
    return [GenRequest(row_id=k, prompt_ids=(1, 2, 3, 4, 5, 6, 7), messages=None, thinking=False, max_new=4,
                       sampling=None, seed=0, stop_ids=frozenset({2}),
                       prefix=types.SimpleNamespace(key=k, length=length)) for k in keys]


def test_built_documents_are_published_before_any_wait_for_room(tmp_path) -> None:
    """Other runs' files may grow between two looks at the cap: whenever the producer waits for room, every document
    it built is already published (else its rows never run, never free room, and two runs wait on each other)."""
    receiver = types.SimpleNamespace(cache=types.SimpleNamespace(bytes_per_token=lambda: 10),
                                     spec=types.SimpleNamespace(revision="r"))
    calls = iter(range(10**6))
    p = V.PrefixProducer(receiver, tmp_path, cap=100, chunk=None, plugin=PER_TOKEN,   # type: ignore[arg-type]
                         others=lambda: 0 if next(calls) == 0 else 100)   # room at the first look, none after
    p._rows = lambda d: None                                              # type: ignore[method-assign]
    a, b = p.docs(_toy("AB"))
    p.prepare(a, lambda: None)
    flushed: list[str] = []
    t = threading.Thread(target=p.prepare, args=(b, lambda: flushed.append("A")), daemon=True)
    t.start()
    t.join(0.5)
    assert flushed or not t.is_alive()
    p.stop()
    t.join(5)
    assert not t.is_alive()


def test_a_stopped_producer_exits_instead_of_building_on(tmp_path) -> None:
    """After the decode failed, a producer waiting for room raises (its thread ends) rather than build the next
    document into a directory about to be removed."""
    receiver = types.SimpleNamespace(cache=types.SimpleNamespace(bytes_per_token=lambda: 10),
                                     spec=types.SimpleNamespace(revision="r"))
    p = V.PrefixProducer(receiver, tmp_path, cap=60, chunk=None, plugin=PER_TOKEN)   # type: ignore[arg-type]
    p._make = lambda d: None                                              # type: ignore[method-assign]
    a, b = p.docs(_toy("AB"))
    p.build(a)
    err: list[BaseException] = []

    def go() -> None:
        try:
            p.build(b)
        except RuntimeError as e:
            err.append(e)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(0.3)
    assert t.is_alive()
    p.stop()
    t.join(5)
    assert not t.is_alive() and err and p.built == ["A"]


def test_a_failed_decode_leaves_no_producer_running(roots, served) -> None:  # noqa: ANN001
    """A sink error mid-run: the call raises only after its producer thread ended (no build left holding the source
    or writing into the removed run directory)."""
    full = FakeMlaAdapter.build(FakeConfig(family="mla_dsa"))
    reqs = _mapped_reqs(full)
    for r in reqs:
        bridge.save_head_slots(full, r.prefix.head)
    small = VllmServer(**{**SRV.__dict__, "shm_gb": 1e-12})   # one document at a time: the producer waits for room
    g = V.VllmGenerator(small, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(full.spec),
                        client=httpx.Client(transport=httpx.MockTransport(FakeServer())))

    def sink(res):  # noqa: ANN001, ANN202
        raise KeyError("sink failed")

    with pytest.raises(KeyError, match="sink failed"):
        g.run(reqs, sink, done=frozenset())
    assert not [t for t in threading.enumerate() if t.name == "kvt-vllm-prefixes"]
    assert g.built == ["map|doc0"]                 # the next document waited for room, then nothing more
    assert not (V.run_dir(small) / "kv").exists() or not list((V.run_dir(small) / "kv").iterdir())


def test_run_alive_refuses_a_reused_pid(tmp_path) -> None:
    """A run directory is a live run's only when its pid runs and started before the directory last changed: a dead
    run's pid taken by a later process does not keep the directory (nor its bytes under the cap)."""
    import os

    me = str(os.getpid())
    assert V.run_alive(me, time.time())
    started = V._started(me)
    assert started is not None and started[1] != "Z"
    assert not V.run_alive(me, started[0] - 60.0)     # changed a minute before this process started: not its run
    assert not V.run_alive("0", time.time()) and not V.run_alive("999999999", time.time())
    kv = tmp_path / "kv"
    (kv / f"{me}-0000aaaa").mkdir(parents=True)
    old = kv / f"{me}-0000bbbb"
    old.mkdir()
    os.utime(old, (started[0] - 60.0, started[0] - 60.0))
    assert [d.name for d in V.sweep(kv)] == [old.name] and (kv / f"{me}-0000aaaa").is_dir()


def test_held_elsewhere_survives_a_run_finishing_meanwhile(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """Another run removing its directory while the cap is counted is not an error (it holds nothing then)."""
    kv = tmp_path / "kv"
    for name in ("1-0000aaaa", "2-0000bbbb"):
        (kv / name).mkdir(parents=True)
        (kv / name / "x.safetensors").write_bytes(b"x" * 3)
    real = Path.iterdir

    def racy(self):  # noqa: ANN001, ANN202
        if self.name == "2-0000bbbb":
            raise FileNotFoundError(self)
        return real(self)

    monkeypatch.setattr(Path, "iterdir", racy)
    assert V.held_elsewhere(kv / "9-0000cccc", alive=lambda pid, since: True) == 3


def _mapped_gen(fake: FakeServer, **srv) -> tuple[V.VllmGenerator, list[GenRequest]]:  # noqa: ANN003
    full = FakeMlaAdapter.build(FakeConfig(family="mla_dsa"))
    reqs = _mapped_reqs(full)
    for r in reqs:
        bridge.save_head_slots(full, r.prefix.head)
    g = V.VllmGenerator(VllmServer(**{**SRV.__dict__, **srv}), tok=TOK, loop=RULES.loop,
                        receiver=FakeMlaAdapter.layout_only(full.spec),
                        client=httpx.Client(transport=httpx.MockTransport(fake)))
    g.sleep = lambda s: None
    return g, reqs


def test_mapped_run_checks_the_server_injection_counter(roots, served) -> None:  # noqa: ANN001
    """A mapped run passes when the counter rose by its prefix tokens (other clients' injections only add) and fails
    loudly, naming the rows written, when the server injected less than ``injection_min_ratio`` of them."""
    fake = FakeServer(counts=0.97)
    fake.injected = 5e6                               # another step's injections before and during this run
    g, reqs = _mapped_gen(fake, inflight=16)
    got: list = []
    g.run(reqs, got.append, done=frozenset())
    assert len(got) == len(reqs) and fake.metrics_reads == 2          # before, and after the last reply
    for counts in (0.0, 0.5):
        fake = FakeServer(counts=counts)
        g, reqs = _mapped_gen(fake, inflight=16)
        with pytest.raises(V.InjectionMissing, match=r"injected \d+ tokens while this run sent 72 mapped prefix "
                                                      r"tokens .* the 6 rows"):
            g.run(reqs, lambda r: None, done=frozenset())
        assert fake.metrics_reads == 1 + SRV.attempts                 # re-read while short (the counter may lag)
    fake = FakeServer(counts=0.5)
    g, reqs = _mapped_gen(fake, injection_min_ratio=0.4)
    g.run(reqs, lambda r: None, done=frozenset())
    assert fake.metrics_reads == 3                                    # before, after `inflight` (4) replies, at the end


def test_injection_check_fails_early_and_waits_for_a_lagging_counter(roots, served) -> None:  # noqa: ANN001
    """The first check runs after ``inflight`` mapped replies, before more rows are written; a counter that catches
    up on a re-read passes."""
    fake = FakeServer(counts=0.0)
    g, reqs = _mapped_gen(fake, inflight=1)
    got: list = []
    with pytest.raises(V.InjectionMissing, match="the 0 rows"):
        g.run(reqs, got.append, done=frozenset())
    assert got == []
    fake = FakeServer(counts=0.0)
    g, reqs = _mapped_gen(fake, inflight=16)
    reads = []

    def late(s: float) -> None:   # the counter records this run's tokens only after the first short read
        reads.append(s)
        fake.injected = 72.0

    g.sleep = late
    g.run(reqs, lambda r: None, done=frozenset())
    assert reads and fake.metrics_reads == 3


def test_native_runs_never_read_the_counter(roots, served) -> None:  # noqa: ANN001
    fake = FakeServer(counts=0.0)
    g = gen_for(fake)
    reqs = [GenRequest(row_id=f"r{i}|first", prompt_ids=(5, 6, 7), messages=None, thinking=False, max_new=8,
                       sampling=None, seed=i, stop_ids=frozenset({2}), stop_loops=True) for i in range(3)]
    g.run(reqs, lambda r: None, done=frozenset())
    assert fake.metrics_reads == 0


def test_unreadable_metrics_fail_before_any_build(roots, served) -> None:  # noqa: ANN001
    """The counter is read before the producer starts: a server without /metrics fails the run with no build left
    running into the run directory being removed."""
    class NoMetrics(FakeServer):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(503) if request.url.path == "/metrics" else super().__call__(request)

    g, reqs = _mapped_gen(NoMetrics())
    with pytest.raises(RuntimeError, match="no /metrics"):
        g.run(reqs, lambda r: None, done=frozenset())
    assert not [t for t in threading.enumerate() if t.name == "kvt-vllm-prefixes"] and g.built == []


def test_injection_check_ignores_failed_rows_and_refuses_a_restarted_server(roots, served) -> None:  # noqa: ANN001
    """Rows that never decoded count no tokens (a run ending with pending rows passes); a counter that fell (the
    server restarted mid-run) is a ServerMismatch, never an InjectionMissing blamed on the map."""
    fake = FakeServer(fail=frozenset({"it4|first", "it5|first"}))
    g, reqs = _mapped_gen(fake, inflight=2)
    got: list = []
    g.run(reqs, got.append, done=frozenset())
    assert sum(r.finish == "error" for r in got) == 2 and fake.injected == 48.0
    fake = FakeServer()
    fake.injected = 5e6
    g, reqs = _mapped_gen(fake, inflight=16)

    def restart(res) -> None:  # noqa: ANN001
        fake.injected = 12.0

    with pytest.raises(V.ServerMismatch, match="restarted during this run"):
        g.run(reqs, restart, done=frozenset())


@pytest.mark.parametrize(("layers", "visible", "want"), [
    (("cuda:0", "cuda:0"), "0", "cpu"),          # the source shares the server's GPU 0: host RAM
    (("cuda:0",), "1", "cuda:0"),                # physical GPU 1, the server holds 0
    (("cuda:0",), "", "cpu"),                    # no CUDA_VISIBLE_DEVICES: cuda:0 is physical 0
    (("cuda:0", "cuda:1"), "2,0", "cpu"),        # one of the source's GPUs is the server's
    (("cuda:0", "cuda:1"), "2,3", "cuda:0"),
    (("cpu",), "1", "cpu"),
    (("cuda:0",), "GPU-abc", "cpu"),             # unreadable ids: host RAM
    (("cuda:1",), "1", "cpu"),                   # beyond the visible list
])
def test_prefix_device_is_the_source_gpu_unless_the_server_holds_it(layers, visible, want) -> None:  # noqa: ANN001
    from kvt.evals.run import prefix_device

    devs = tuple(torch.device(d) for d in layers)
    source = types.SimpleNamespace(layer_devices=devs, input_device=devs[0])
    assert prefix_device(source, SRV, visible) == want   # type: ignore[arg-type]


def test_a_gpu_prefix_out_of_memory_rebuilds_it_and_later_ones_in_host_ram(tmp_path, monkeypatch, caplog) -> None:  # noqa: ANN001
    """A layout receiver on a GPU that runs out of memory: one cold slow-path WARNING, the document rebuilds on a
    host layout and every later one builds there."""
    from kvt.models import registry

    spec = types.SimpleNamespace(revision="r")
    gpu = types.SimpleNamespace(weightless=True, input_device=torch.device("cuda:0"), spec=spec)
    host = types.SimpleNamespace(weightless=True, input_device=torch.device("cpu"), spec=spec,
                                 cache_rows=lambda cache, n: {"k": [cache[:, :n]]})
    monkeypatch.setattr(registry, "layout_only", lambda s, device: host if device == "cpu" else None)
    on: list = []

    class Prefix:
        length = 3

        def build(self, receiver, chunk):  # noqa: ANN001, ANN202
            on.append(receiver)
            if receiver is gpu:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 9 GiB")
            return torch.ones(2, 5)

    saved: list = []
    plugin = types.SimpleNamespace(save=lambda path, rows, extra: saved.append(rows))
    p = V.PrefixProducer(gpu, tmp_path, cap=1 << 30, chunk=None, plugin=plugin)   # type: ignore[arg-type]
    with caplog.at_level("WARNING"):
        for key in ("a", "b"):
            p.build(V._Doc(key=key, reqs=[], prefix=Prefix()))
    assert on == [gpu, host, host] and p.receiver is host and len(saved) == 2
    assert tuple(saved[0]["k"][0].shape) == (2, 3)
    assert [r.message for r in caplog.records if "SLOW PATH vllm prefix on gpu" in r.message] != []
