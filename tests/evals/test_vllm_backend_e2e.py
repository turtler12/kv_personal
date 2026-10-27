"""A mapped arm on backend ``vllm:<server>`` through the real eval path (``run_loaded`` -> ``run_works`` ->
``VllmGenerator`` -> fake HTTP server): every request carries its mapped prefix, every body its kv file with the
prompt's context length, the file holds the full-weight receiver's mapped build (not the native one), a prefix-less
request is refused, and rows carry vLLM provenance under the hf result key."""

from __future__ import annotations

import json

import httpx
import pytest
import torch
from h_evals_util import make_spec
from safetensors import safe_open
from test_vllm_roundtrip import RULES, TOK, bench, rows_of  # noqa: F401
from test_vllm_server import FakeServer, _scaled

from kvt import paths
from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import BackendId, SpeedConfig, VllmServer
from kvt.evals import run as R
from kvt.evals.arms import MappedPrefix, NativePrefix
from kvt.evals.base import ArmId
from kvt.evals.protocol import build_prompt, head_ids
from kvt.gen import vllm as V
from kvt.maps import bridge
from kvt.store.rowlog import read_with_shards
from kvt_vllm import arch, code_digest
from tests.fakes.fake_adapter import FakeConfig, FakeMlaAdapter

FULL = FakeMlaAdapter.build(FakeConfig(family="mla_dsa"))
RECV = FULL.spec
SRV = VllmServer(name="fake-e2e", model=RECV.name, port=1, devices=(0,), gpu_memory_utilization=0.5,
                 max_model_len=10_000, inflight=4, shm_gb=1.0, build_chunk=4096, attempts=1)
SMAP = _scaled(FULL)                       # 0.9 * identity: the mapped cache differs from the native one
MODELS = {RECV.name: RECV}


def _arm(backend: BackendId) -> ArmId:
    return ArmId(kind="mapped", label="map:scaled", model=RECV.name, backend=backend, source=RECV.name,
                 pair="toy__toy", map_digest=SMAP.digest(), map_dtype="fp32", map_run_key="0" * 16)


ARM = _arm(BackendId(kind="vllm", server=SRV))
HF_ARM = _arm(BackendId(kind="hf"))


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


class SpyGenerator(V.VllmGenerator):
    """VllmGenerator recording every request it is given (first passes and the sink's follow-ups)."""

    def __init__(self, *a, **kw) -> None:  # noqa: ANN002, ANN003
        super().__init__(*a, **kw)
        self.seen: list = []
        self.sleep = lambda s: None

    def run(self, reqs, sink, *, done):  # noqa: ANN001, ANN201
        reqs = list(reqs)
        self.seen += reqs

        def spy(res):  # noqa: ANN001, ANN202
            more = list(sink(res) or ())
            self.seen += more
            return more

        return super().run(reqs, spy, done=done)


def _run(spec, fake: FakeServer) -> tuple[SpyGenerator, object]:  # noqa: ANN001
    g = SpyGenerator(SRV, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(RECV),
                     client=httpx.Client(transport=httpx.MockTransport(fake)))
    loaded = R.Loaded(model=RECV, tok=TOK, source=FULL, slot_map=SMAP, generator=g)
    path = R.run_loaded(spec, ARM, loaded, models=MODELS, n=6, items="eval", shard=None, n_shards=1,
                        speed=SpeedConfig(), rules=RULES, code_commit="abc")
    return g, path


def _file(path, data: bytes):  # noqa: ANN001, ANN202
    path.write_bytes(data)
    return path


def _saved(g: V.VllmGenerator, path, rows, key: str):  # noqa: ANN001, ANN202
    """``rows`` written as the generator's prefix producer writes a file."""
    g.plugin.save(path, rows, extra={"prefix": key, "revision": str(RECV.revision)})
    return path


def _tensors(path) -> tuple[dict, dict]:  # noqa: ANN001
    with safe_open(str(path), "pt") as f:
        return dict(f.metadata() or {}), {k: f.get_tensor(k) for k in f.keys()}


def test_vllm_mapped_arm_end_to_end(roots, bench, served, tmp_path) -> None:  # noqa: ANN001, F811
    spec = make_spec()
    prompts = {it.id: build_prompt(spec, it, model=RECV, tok=TOK, qonly=False) for it in bench.eval_items}
    head = head_ids(spec, RECV, TOK, True)
    assert head and all(p.context_len > len(head) for p in prompts.values())
    bridge.save_head_slots(FULL, head)          # the layout-only receiver's stored native head rows
    fake = FakeServer()
    g, path = _run(spec, fake)

    # (a) every request the generator got is mapped (this arm's source, map, dtype, head; the prompt's context ids)
    assert sorted(r.row_id for r in g.seen) == sorted([f"it{i}|first" for i in range(6)] + ["it1|retry"])
    for r in g.seen:
        p = prompts[r.row_id.split("|")[0]]
        assert isinstance(r.prefix, MappedPrefix), r.row_id
        assert r.prefix.source is FULL and r.prefix.slot_map is SMAP and r.prefix.map_dtype == "fp32"
        assert r.prefix.ids == p.ids[:p.context_len] and r.prefix.head == head and r.prompt_ids == p.ids
    keys = {r.prefix.key for r in g.seen}
    assert len(keys) == 2 and sorted(g.built) == sorted(keys)          # one prefix file per document
    assert sorted(b["user"].split("/", 1)[1] for b in fake.bodies) == sorted(r.row_id for r in g.seen)
    for b in fake.bodies:
        row = b["user"].split("/", 1)[1]
        p = prompts[row.split("|")[0]]
        kv = b.get("kv_transfer_params")
        assert kv is not None, row
        assert kv["kvt_n_ctx"] == p.context_len > 0 and b["prompt"] == list(p.ids), row

    # (b) the served file = the full-weight receiver's mapped build of the prefix, and not the native build
    rows = rows_of(path)
    assert all(r.finish in ("stop", "length") for r in rows.values()), {k: r.finish for k, r in rows.items()}
    for row in ("it0|first", "it1|retry", "it3|first"):
        req = next(r for r in g.seen if r.row_id == row)
        p = prompts[row.split("|")[0]]
        ref = MappedPrefix(key=req.prefix.key, ids=p.ids[:p.context_len], source=FULL, slot_map=SMAP,
                           map_dtype="fp32", head=head)
        with torch.inference_mode():
            want = FULL.cache_rows(ref.build(FULL, SRV.build_chunk), p.context_len)
            native = FULL.cache_rows(NativePrefix(req.prefix.key, ref.ids).build(FULL), p.context_len)
        meta, got = _tensors(_file(tmp_path / f"{row}.served.safetensors", fake.file_bytes[row]))
        ref_meta, ref_t = _tensors(_saved(g, tmp_path / f"{row}.ref.safetensors", want, req.prefix.key))
        assert meta == ref_meta, (meta, ref_meta)
        assert sorted(got) == sorted(ref_t)
        for k in ref_t:
            assert torch.equal(got[k], ref_t[k]), (row, k)
        _, nat_t = _tensors(_saved(g, tmp_path / f"{row}.native.safetensors", native, req.prefix.key))
        assert sorted(nat_t) == sorted(got)
        assert any(not torch.allclose(got[k].float(), nat_t[k].float(), atol=1e-3) for k in got), row
    assert not list((V.run_dir(SRV) / "kv").glob("*/*.safetensors"))   # every file deleted after its rows

    # (d) vLLM provenance on every row, written under the hf arm's result key and path
    plugin = arch.for_model_type("glm_moe_dsa").served
    for rid, r in rows.items():
        assert r.sampler == "vllm-0.32.0" and r.served["engine"] == "vllm-0.32.0", rid
        assert r.served["server"] == SRV.name and plugin.items() <= r.served.items(), rid
    rkey = result_key(spec=spec, bench_version=bench.version, items="eval", arm=arm_fields(HF_ARM, MODELS),
                      sampling=RECV.sampling, rules=RULES)
    assert path == paths.hot(paths.result_rel(spec.id, HF_ARM.path_segment(), rkey))
    assert read_with_shards(path)[0]["result_key"] == rkey


def test_prefixless_mapped_requests_are_refused(roots, bench, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """The old prefix rule (every non-hf backend gets the whole turn) on a vLLM mapped arm: the generator refuses
    before any completion is posted, and no row is written."""
    spec = make_spec()
    bridge.save_head_slots(FULL, head_ids(spec, RECV, TOK, True))
    real = R.prefix_provider
    monkeypatch.setattr(R, "prefix_provider",
                        lambda arm, *a, **kw: None if arm.backend.kind != "hf" else real(arm, *a, **kw))
    fake = FakeServer()
    with pytest.raises(ValueError, match="without its mapped prefix"):
        _run(spec, fake)
    assert fake.bodies == []
    assert not list(paths.hot_root().glob("results/**/*.jsonl"))
