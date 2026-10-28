"""DeepSeek-V4 training rows from vLLM (CPU, tiny Flash / Pro, fake paged caches + connector metadata): a strided
capture over a multi-step chunked prefill of several requests per step (out-of-window blocks freed and reused between
steps) equals the HF ``to_slots`` at the stride positions; a TP 2 rank > 0 reads and writes nothing; the hidden-state
hook (either runner) accumulates chunked steps and saves exactly the rows >= start; the clients refuse state slots."""

from __future__ import annotations

import enum
import json
import random
import sys
import types
from pathlib import Path

import httpx
import pytest
import torch

from kvt.config.schema import VllmServer
from kvt.gen import vllm as V
from kvt.gen.vllm_source import VllmSource, VllmTeacher
from kvt.models import registry
from kvt.models.base import Placement
from kvt.models.dsv4 import ROPE_KIND, STATE_SLOTS, Dsv4Adapter
from kvt.train.batching import output_head
from kvt_vllm import arch, code_digest, tokenizer_sha
from kvt_vllm import dsv4 as D
from kvt_vllm import layout as L
from tests.fixtures.tiny_models import build
from tests.models_dsv4.test_dsv4 import _ids
from tests.models_dsv4.test_dsv4_vllm import GROUPS, NB, NULL, Paged

CPU = Placement(devices=("cpu",))
BLOCKS = ("csa", "csa_index", "hca")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("dsv4_train")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        fx = {n: build(n, base / "tiny") for n in ("dsv4_flash", "dsv4_pro")}
        yield fx, {n: Dsv4Adapter.load(f.spec, CPU) for n, f in fx.items()}


@pytest.fixture(autouse=True)
def run_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))


class Runners:
    """Stub vLLM runner classes: the methods the hidden-state hook patches."""

    class GPUModelRunner:
        def _get_prompt_logprobs_dict(self, hidden_states, num_scheduled_tokens):  # noqa: ANN001, ANN202
            return {}

    class PromptLogprobsWorker:
        def compute_prompt_logprobs(self, logits_fn, hidden_states, input_batch, *a):  # noqa: ANN001, ANN002, ANN202
            return {}


@pytest.fixture
def inject(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """``kvt_vllm.inject`` on stubs of the vLLM names it imports (base class, TP rank, both runners)."""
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
    runners = types.SimpleNamespace(v1=type("GPUModelRunner", (Runners.GPUModelRunner,), {}),
                                    v2=type("PromptLogprobsWorker", (Runners.PromptLogprobsWorker,), {}))
    gmr = types.ModuleType("vllm.v1.worker.gpu_model_runner")
    gmr.GPUModelRunner = runners.v1
    plw = types.ModuleType("vllm.v1.worker.gpu.sample.prompt_logprob")
    plw.PromptLogprobsWorker = runners.v2
    mods = {"vllm": types.ModuleType("vllm"), "vllm.distributed": types.ModuleType("vllm.distributed"),
            base.__name__: base, gmr.__name__: gmr, plw.__name__: plw}
    for name in ("vllm.distributed.kv_transfer", "vllm.distributed.kv_transfer.kv_connector",
                 "vllm.distributed.kv_transfer.kv_connector.v1", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu",
                 "vllm.v1.worker.gpu.sample"):
        mods[name] = types.ModuleType(name)
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.delitem(sys.modules, "kvt_vllm.inject", raising=False)
    import kvt_vllm.inject as mod

    mod.runners = runners
    yield mod
    sys.modules.pop("kvt_vllm.inject", None)


def _cfg(hf, tp: int = 1, revision: str = "rev0123456789"):  # noqa: ANN001, ANN202
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                              pipeline_parallel_size=1, tensor_parallel_size=tp),
        cache_config=types.SimpleNamespace(cache_dtype="bfloat16", enable_prefix_caching=False),
        model_config=types.SimpleNamespace(hf_config=hf, model=f"/hub/models--x/snapshots/{revision}"),
        kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config={}))


def _blocks(tables: list[list[int]]):  # noqa: ANN202
    return types.SimpleNamespace(blocks=[[types.SimpleNamespace(block_id=b) for b in t] for t in tables])


def _out(new: list, cached: list, plan: dict[str, int]):  # noqa: ANN001, ANN202
    return types.SimpleNamespace(
        scheduled_new_reqs=[types.SimpleNamespace(req_id=r, num_computed_tokens=c) for r, c in new],
        scheduled_cached_reqs=types.SimpleNamespace(req_ids=[r for r, _, _ in cached],
                                                    new_block_ids=[b for _, b, _ in cached],
                                                    num_computed_tokens=[c for _, _, c in cached], resumed_req_ids=set()),
        num_scheduled_tokens=dict(plan))


class Server:
    """One tiny V4 vLLM engine: the scheduler + worker connectors on bf16 paged caches (``Paged``), each step's
    "forward" writing its tokens' sliding rows (HF rows, RoPE'd), out-of-window blocks freed and refilled with junk
    after the step (vLLM reuses them), the block / state rows filled when a request's prefill ends."""

    def __init__(self, inject, a: Dsv4Adapter, *, tp: int = 1, seed: int = 0) -> None:  # noqa: ANN001
        self.inject, self.a = inject, a
        self.paged = p = Paged(a, "bfloat16")
        names: list[list[str]] = [[] for _ in p.bs]
        for n, g in p.group.items():
            names[g].append(n)
        self.kcc = types.SimpleNamespace(kv_cache_groups=[types.SimpleNamespace(
            layer_names=names[g], kv_cache_spec=types.SimpleNamespace(block_size=bs)) for g, bs in enumerate(p.bs)])
        cfg = registry.hf_config(a.spec)
        vc = _cfg(cfg, tp, a.spec.revision)
        self.sched = inject.KvtInjectConnector(vc, inject.KVConnectorRole.SCHEDULER, self.kcc)
        self.worker = w = inject.KvtInjectConnector(vc, inject.KVConnectorRole.WORKER, self.kcc)
        w.layout = D.Dsv4Cache(cfg, "bfloat16", **GROUPS)
        mods = D.Dsv4Cache(cfg, "bfloat16", **GROUPS)
        p.bind(mods, a)
        w.modules = mods._modules
        w.register_kv_caches(p.caches)
        self.rng = random.Random(seed)
        self.pool = [self.rng.sample(range(1, NB), NB - 1) for _ in p.bs]
        self.reqs: dict[str, types.SimpleNamespace] = {}
        self.files: dict[str, Path] = {}

    def add(self, rid: str, ids: list[int], params: dict) -> None:  # noqa: ANN001
        with torch.no_grad():
            full = self.a.capture_slots(torch.tensor([ids]))          # every position's pre-RoPE rows
            rows = self.a.cache_rows(self.a.prefill(torch.tensor([ids])).cache, len(ids))
        self.reqs[rid] = types.SimpleNamespace(request_id=rid, kv_transfer_params=params, num_prompt_tokens=len(ids),
                                               num_computed_tokens=0, ids=ids, full=full, rows=rows, tables=None)

    def _alloc(self, r, end: int) -> list[list[int]]:  # noqa: ANN001
        new = []
        for g, bs in enumerate(self.paged.bs):
            have = len(r.tables[g]) if r.tables is not None else 0
            new.append([self.pool[g].pop() for _ in range(-(-end // bs) - have)])
        return new

    def step(self, plan: dict[str, int], hook=None) -> set[str] | None:  # noqa: ANN001
        """One engine step prefilling ``plan`` (request -> tokens; ``hook()`` = the runner's sampling after the
        forward); returns the worker's saved captures."""
        new, cached = [], []
        for rid, n in plan.items():
            r = self.reqs[rid]
            got = self._alloc(r, r.num_computed_tokens + n)
            if r.tables is None:
                r.tables = got
                self.sched.get_num_new_matched_tokens(r, 0)
                self.sched.update_state_after_alloc(r, _blocks(r.tables), 0)
                new.append((rid, 0))
            else:
                for g, b in enumerate(got):
                    r.tables[g].extend(b)
                cached.append((rid, tuple(got), r.num_computed_tokens))
        meta = self.sched.build_connector_meta(_out(new, cached, plan))
        w = self.worker
        w.bind_connector_metadata(meta)
        w.start_load_kv(None)
        for rid, n in plan.items():      # the forward: this step's sliding rows
            r = self.reqs[rid]
            c, e = r.num_computed_tokens, r.num_computed_tokens + n
            self._write_swa(r, c, e)
        if hook is not None:
            hook()
        for rid, n in plan.items():
            self.reqs[rid].num_computed_tokens += n
        w.wait_for_save()
        done = w.get_finished(set())[0]
        for rid in plan:
            r = self.reqs[rid]
            if r.num_computed_tokens == r.num_prompt_tokens:
                self._finish(r)
            self._free(r)
        return done

    def _write_swa(self, r, c: int, e: int) -> None:  # noqa: ANN001
        lay, a = self.worker.layout, self.a
        pos = torch.arange(c, e)
        for name, kv in self.paged.caches.items():
            kind, i, g = lay.layers[name]
            if kind != "swa":
                continue
            slot = "swa_main" if a.lay.types[i] == "sliding_attention" else "swa"
            x = a._rope(r.full[slot][i][:, c:e], pos, ROPE_KIND[a.lay.types[i]])[0]
            cell = L.slots_for(r.tables[g], self.paged.bs[g], c, e)
            lay._put_rows(kind, i, D.cells(kv), cell, x, pos)

    def _finish(self, r) -> None:  # noqa: ANN001
        """The prefill's end: its block / state rows (as the forwards wrote them), then the request finishes."""
        n = r.num_prompt_tokens
        f = self.files["dir"] / f"fill-{r.request_id}.safetensors"
        arch.for_kind("dsv4").save(f, r.rows)
        self.worker.layout.fill(self.paged.caches, str(f), 0, n, self.paged.slots(r.tables, 0, n))
        f.unlink()
        r.finished = self.sched.request_finished_all_groups(r, tuple(r.tables))

    def _free(self, r) -> None:  # noqa: ANN001
        """Blocks wholly before a sliding group's window go back to the pool, junk written into them."""
        for g, (bs, win) in enumerate(zip(self.paged.bs, self.paged.window, strict=True)):
            if not win:
                continue
            for j in range(max(0, r.num_computed_tokens - win + 1) // bs):
                b = r.tables[g][j]
                if b == NULL:
                    continue
                for name, gg in self.paged.group.items():
                    if gg == g:
                        self.paged.raw[name][b] = torch.randint(0, 256, self.paged.raw[name][b].shape,
                                                                dtype=torch.uint8)
                r.tables[g][j] = NULL
                self.pool[g].insert(0, b)


def _nrmse(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))


def _check_stride(a: Dsv4Adapter, got: dict, ref: dict, n: int) -> None:
    """``got`` (strided capture slots) == HF ``to_slots`` ``ref`` at the stride positions, every non-state slot."""
    assert set(got) == {s for s in a.cache.slot_names if s not in STATE_SLOTS}
    for s, per in got.items():
        for i, x in enumerate(per):
            r = ref[s][i]
            assert (x is None) == (r is None), (s, i)
            if r is None:
                continue
            assert x.shape == r.shape and x.dtype == r.dtype, (s, i)
            zero = (r == 0).all(-1)
            assert torch.equal((x == 0).all(-1), zero), (s, i)     # blocks not closed yet: zero rows on both
            if (~zero).any():
                assert _nrmse(x[~zero], r[~zero]) < (0.1 if s == "csa_index" else 1e-2), (s, i)


# ------------------------------------------------------------------------------------------------- strided capture
@pytest.mark.parametrize("name", ["dsv4_flash", "dsv4_pro"])
def test_strided_capture_over_chunked_steps_equals_hf_to_slots(tiny, inject, tmp_path: Path, name: str) -> None:
    """Two requests prefilled in chunks over three steps (both in steps 2 and 3); each step's sliding rows read at the
    stride positions before their blocks are reused; the finished captures hold those rows + every closed block."""
    fx, ads = tiny
    a = ads[name]
    srv = Server(inject, a)
    srv.files["dir"] = tmp_path
    stride = 4
    docs = {"A": (_ids(fx[name], 37, seed=1)[0].tolist(), (12, 12, 13)), "B": (_ids(fx[name], 29, seed=2)[0].tolist(),
                                                                              (9, 20))}
    for rid, (ids, _) in docs.items():
        path = tmp_path / f"{rid}.safetensors"
        srv.add(rid, ids, {"kvt_capture": str(path), "kvt_capture_n": len(ids),
                           "kvt_capture_at": list(range(0, len(ids), stride))})
    assert srv.step({"A": 12}) is None
    assert srv.step({"A": 12, "B": 9}) is None
    assert srv.step({"A": 13, "B": 20}) is None
    for rid in docs:
        assert srv.reqs[rid].finished == (True, {"kvt_capture": str(tmp_path / f"{rid}.safetensors")})
    assert srv.step({}) == {"A", "B"}             # the captures copied their rows: blocks may be freed
    srv.worker.shutdown()
    assert not srv.worker._stepped and not srv.sched._strided
    plug = arch.for_kind("dsv4")
    for rid, (ids, _) in docs.items():
        n = len(ids)
        f = L.RowsFile(tmp_path / f"{rid}.safetensors")
        assert f.n == n and f.extra["connector"] == code_digest()
        assert set(f.slots) == set(plug.step_slots + plug.block_slots) & set(a.cache.slot_names)
        rows = {s: [f.get(s, i, 0, n) for i in range(a.cache.n_layers)] for s in f.slots}
        at = torch.arange(0, n, stride)
        got = a.slots_from_strided(rows, n, at)
        got = {s: got[s] for s in f.slots}
        with torch.no_grad():
            ref = a.capture_slots(torch.tensor([ids]), stride=stride)
        _check_stride(a, got, ref, n)


def test_a_tp2_rank_above_0_reads_and_writes_nothing(tiny, inject, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    fx, ads = tiny
    a = ads["dsv4_pro"]
    monkeypatch.setattr(inject, "tp_rank_world", lambda: (1, 2))
    srv = Server(inject, a, tp=2)
    srv.files["dir"] = tmp_path
    assert srv.sched.refusal is None                     # a replicated cache captures at TP 2
    ids = _ids(fx["dsv4_pro"], 29, seed=3)[0].tolist()
    path = tmp_path / "cap.safetensors"
    srv.add("r", ids, {"kvt_capture": str(path), "kvt_capture_n": 29, "kvt_capture_at": [0, 8, 16, 24]})
    srv.step({"r": 16})
    assert not srv.worker._stepped
    srv.step({"r": 13})
    assert srv.step({}) == {"r"} and not path.exists() and not srv.worker._stepped


def test_capture_refusals(inject) -> None:
    assert inject.capture_refusal(4, False, True) is None
    assert "TP 1" in inject.capture_refusal(4, False)
    assert "prefix caching" in inject.capture_refusal(4, True, True)
    with pytest.raises(ValueError, match="increasing"):
        inject.capture_positions({"kvt_capture_n": 8, "kvt_capture_at": [0, 4, 4]})
    with pytest.raises(ValueError, match="increasing"):
        inject.capture_positions({"kvt_capture_n": 8, "kvt_capture_at": [0, 8]})
    r = inject.step_read((0, 4, 8, 12), 3, 6, [[5, 6, 7]], [4])
    assert r.at == (4, 8) and r.slots == ((6 * 4 + 0, 7 * 4 + 0),)
    assert inject.step_read((0, 4), 5, 3, [[5, 6]], [4]) is None
    x = torch.arange(10.0)[:, None]
    parts = [((0, 4), {"swa": [x[0:2], None]}), ((8,), {"swa": [x[2:3], None]}), ((4, 8), {"swa": [x[3:5], None]})]
    got = inject.join_steps(parts, 3)            # positions 4, 8 recomputed (a preemption): their last reads kept
    assert got["swa"][1] is None and torch.equal(got["swa"][0], torch.tensor([[0.0], [3.0], [4.0]]))
    with pytest.raises(ValueError, match="read 3 of the 4"):
        inject.join_steps(parts, 4)


def test_bad_positions_fail_the_capture(tiny, inject, tmp_path: Path) -> None:
    fx, ads = tiny
    srv = Server(inject, ads["dsv4_pro"])
    srv.files["dir"] = tmp_path
    ids = _ids(fx["dsv4_pro"], 9, seed=4)[0].tolist()
    srv.add("r", ids, {"kvt_capture": "/x", "kvt_capture_n": 9, "kvt_capture_at": [3, 1]})
    srv.step({"r": 9})
    delay, params = srv.reqs["r"].finished
    assert delay is False and "increasing" in params["kvt_capture_error"]


# ------------------------------------------------------------------------------------------------- the clients
def _server(a: Dsv4Adapter, devices: tuple[int, ...]) -> VllmServer:
    srv = VllmServer(name=f"v4-{len(devices)}", model=a.spec.name, port=1, devices=devices, gpu_memory_utilization=0.85,
                     max_model_len=4096, inflight=1, shm_gb=1.0, build_chunk=4096, attempts=2)
    d = V.run_dir(srv)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"engine": "vllm-0.32.0", "served_model_name": srv.model, "connector": code_digest(),
           "max_model_len": str(srv.max_model_len), "tp": str(len(devices)), "model_type": "deepseek_v4",
           "revision": a.spec.revision, "tokenizer": tokenizer_sha(a.spec.tokenizer_id), "pid": "0",
           "engine_args": "[]"}
    (d / V.SERVED).write_text(json.dumps(rec))
    return srv


class FakeEngine:
    """/v1/completions on a :class:`Server`: the prompt prefilled in ``chunk``-token steps, a second request's rows
    first in every step's hidden states (runner ``runner``), the reply params the scheduler connector returns."""

    def __init__(self, inject, a: Dsv4Adapter, tmp: Path, chunk: int, runner: str = "v2") -> None:  # noqa: ANN001
        self.inject, self.a, self.tmp, self.chunk, self.runner = inject, a, tmp, chunk, runner
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        body = json.loads(request.content)
        self.bodies.append(body)
        ids, kv = body["prompt"], body["kv_transfer_params"]
        assert body["max_tokens"] == 1 and "prompt_logprobs" not in body
        srv = Server(self.inject, self.a, tp=4 if self.a.spec.name.endswith("pro") else 1)
        srv.files["dir"] = self.tmp
        srv.add("q", ids, kv)
        hidden = self._hidden(ids)
        n, c = len(ids), 0
        while c < n:
            k = min(self.chunk, n - c)
            srv.step({"q": k}, hook=lambda c=c, k=k: self._runner(c, k, hidden))
            c += k
        srv.step({})
        srv.worker.shutdown()
        return httpx.Response(200, json={"choices": [{"text": "x"}], "kv_transfer_params": srv.reqs["q"].finished[1]})

    def _hidden(self, ids: list[int]) -> torch.Tensor:
        """kvt's teacher tensor: the output head's input over the whole prompt [n, d]."""
        fed: list[torch.Tensor] = []
        h = output_head(self.a).register_forward_pre_hook(lambda _m, args: fed.append(args[0]))
        try:
            with torch.no_grad():
                self.a.prefill(torch.tensor([ids]), logits_to_keep=len(ids))
        finally:
            h.remove()
        return torch.cat([f[0] for f in fed])[-len(ids):]

    def _runner(self, c: int, k: int, hidden: torch.Tensor) -> None:
        """The runner's per-step entry point on [another request's 3 rows | this step's rows]."""
        rows = torch.cat([torch.randn(3, hidden.shape[1]).to(hidden.dtype), hidden[c:c + k]])
        if self.runner == "v2":
            batch = types.SimpleNamespace(req_ids=["other", "q"], num_computed_prefill_tokens_np=[0, c],
                                          num_scheduled_tokens=[3, k], query_start_loc_np=[0, 3, 3 + k])
            self.inject.runners.v2().compute_prompt_logprobs(None, rows, batch, None, None, None)
        else:
            run = self.inject.runners.v1()
            run.requests = {"q": types.SimpleNamespace(num_computed_tokens=c),
                            "other": types.SimpleNamespace(num_computed_tokens=0)}
            run.input_batch = types.SimpleNamespace(req_id_to_index={"other": 0, "q": 1})
            run.query_start_loc = types.SimpleNamespace(np=[0, 3, 3 + k])
            run._get_prompt_logprobs_dict(rows, {"other": 3, "q": k})


def _client(cls, srv: VllmServer, a: Dsv4Adapter, fake: FakeEngine):  # noqa: ANN001, ANN202
    c = cls(srv, a.spec, client=httpx.Client(transport=httpx.MockTransport(fake)))
    c.sleep = lambda _t: None
    return c


@pytest.mark.parametrize("name, devices", [("dsv4_flash", (0,)), ("dsv4_pro", (0, 1, 2, 3))])
def test_vllm_source_capture_stride(tiny, inject, tmp_path: Path, name: str, devices: tuple[int, ...]) -> None:
    """The client on a TP 1 Flash / TP 4 Pro server: strided rows of a chunked prefill == HF ``to_slots`` at the
    stride positions; the compressor states are refused before any request."""
    fx, ads = tiny
    a = ads[name]
    fake = FakeEngine(inject, a, tmp_path, chunk=10)
    src = _client(VllmSource, _server(a, devices), a, fake)
    assert set(src.stride_slots()) == {s for s in a.cache.slot_names if s not in STATE_SLOTS}
    ids = _ids(fx[name], 37, seed=6)
    with torch.no_grad():
        got = src.capture_stride(ids, torch.arange(0, 37, 4))
        ref = a.capture_slots(ids, stride=4)
    _check_stride(a, got, ref, 37)
    assert fake.bodies[-1]["kv_transfer_params"]["kvt_capture_at"] == list(range(0, 37, 4))
    assert not list((V.run_dir(src.server) / "capture").glob("*"))     # the rows file consumed
    with pytest.raises(ValueError, match="no per-token rows of \\['csa_state'\\]"):
        src.capture_stride(ids, [0, 4], slots=("swa", "csa_state"))
    assert len(fake.bodies) == 1


@pytest.mark.parametrize("runner", ["v1", "v2"])
def test_vllm_teacher_hidden_is_the_head_input_from_start(tiny, inject, tmp_path: Path, runner: str) -> None:
    """The hook accumulates three chunked steps (another request's rows first in each) and saves exactly the prompt
    positions >= start: kvt's teacher tensor (the output head's input) bitwise."""
    fx, ads = tiny
    a = ads["dsv4_pro"]
    fake = FakeEngine(inject, a, tmp_path, chunk=9, runner=runner)
    t = _client(VllmTeacher, _server(a, (0, 1, 2, 3)), a, fake)
    ids = _ids(fx["dsv4_pro"], 25, seed=8)[0].tolist()
    got = t.hidden(ids, 7)
    want = fake._hidden(ids)[7:]
    assert got.shape == (18, a.lay.hidden) and got.dtype == want.dtype and torch.equal(got, want)
    assert fake.bodies[-1]["kv_transfer_params"] == {"kvt_hidden": fake.bodies[-1]["kv_transfer_params"]["kvt_hidden"],
                                                     "kvt_hidden_start": 7}
    with pytest.raises(ValueError, match="outside"):
        t.hidden(ids, 25)


def test_hidden_rows_on_rank_above_0_are_not_written(tiny, inject, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _, ads = tiny
    a = ads["dsv4_pro"]
    srv = Server(inject, a, tp=2)
    meta = inject.KvtInjectMetadata(hiddens={"q": inject.Hidden(str(tmp_path / "h.safetensors"), 2, 6)})
    srv.worker.bind_connector_metadata(meta)
    monkeypatch.setattr(inject, "tp_rank_world", lambda: (1, 2))
    srv.worker.take_hidden([("q", 0, 6, 0)], torch.zeros(6, 4))
    srv.worker.shutdown()
    assert not (tmp_path / "h.safetensors").exists()
    srv.worker.bind_connector_metadata(inject.KvtInjectMetadata(drops={"q"}))
    assert not srv.worker.hidden


def test_train_gate_helpers(tiny, inject, tmp_path: Path) -> None:
    """The gate's HF teacher rows (a chunked prefill) are kvt's teacher tensor; its per-token KL is 0 on itself."""
    from kvt_vllm.gates import train_gate as G

    fx, ads = tiny
    a = ads["dsv4_pro"]
    ids = _ids(fx["dsv4_pro"], 25, seed=9)[0].tolist()
    want = FakeEngine(inject, a, tmp_path, chunk=9)._hidden(ids)[5:]
    got = G.hf_hidden(a, ids, 5, chunk=8)
    assert got.shape == want.shape and _nrmse(got, want) < 1e-2
    w = G._module_head(a)
    assert torch.equal(G.kl_rows(w, got, got, rows=7), torch.zeros(20))
    kl = G.kl_rows(w, got, got + 0.5 * torch.randn_like(got.float()).to(got.dtype), rows=7)
    assert kl.shape == (20,) and bool((kl > 0).all())
