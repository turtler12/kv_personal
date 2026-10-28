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
