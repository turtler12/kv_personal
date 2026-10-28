"""``train_rows = "vllm"`` on the tiny DeepSeek-V4 Flash -> Pro pair (CPU): the plan's capture steps (Pro: targets,
teacher; Flash: sources, prefixes) with their server states, then capture -> stats -> fit with in-process fakes of the
vLLM row / teacher clients backed by the same tiny HF models; the map equals the HF two-phase masked map (bitwise moments
and stage-1 base, stage-2 curve from the preloaded teacher memo = the lazy teacher's), the fit loads no HF source and
runs no teacher forward, and the scratch is empty afterwards."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest
import torch

from tests.e2e import e2e_util as E
from tests.fixtures import tiny_models as tm

PAIR = "tiny-dsv4_flash__tiny-dsv4_pro"
SERVERS = {"pro-srv": ("tiny-dsv4_pro", [0, 1]), "flash-srv": ("tiny-dsv4_flash", [0])}
OVERRIDE = {k: v for k, v in E.MAP_OVERRIDE.items() if not k.startswith(("stage2.data", "stage2.cont"))}
OVERRIDE.update({
    "stage1.band": "type_abs_depth", "stage1.token_features": "embed_t_tm1", "stage1.states": "masked",
    "stage2.data": {"kind": "corpus", "source": "pool", "name": "tiny-pool-dsv4", "families": {}, "n_train": 2,
                    "n_heldout": 1, "context_len": 40, "scan_limit": 100, "doc_overlap": "allow", "prefix_mix": [],
                    "pair_shuffle": "none"},
    "stage2.cont": {"source": "document", "mode": "fixed", "length": 8, "supervise": "both", "window": "turn_prefix",
                    "supervise_question": False, "on_unclosed": "drop"}})
PIPELINE = f"""gpus = 2
retries = 0
retry_backoff_s = []
screen_n = 3

[[jobs]]
pair = "{PAIR}"
maps = ["kvm", "kvm_vllm"]
controls = []
evals = ["tiny_choice"]
think = ["off"]
arms = ["native:receiver"]
"""


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def _tree(root: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch, second: tuple[str, str] = ("kvm_vllm", "train_rows"),
          pipeline: str = PIPELINE):  # noqa: ANN202
    """The tiny tree with maps ``kvm`` and ``second`` = (name, override key set to "vllm"); returns (dag, specs)."""
    from kvt import paths
    from kvt.evals import benches
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint
    from kvt.pipeline.dag import load_context, plan
    from tests.data.g_data_util import POOL_PROV, write_pin, write_prompt_set

    monkeypatch.setenv("KVT_HOT", str(root / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(root / "durable"))
    monkeypatch.setitem(benches.BENCHES, "tinybench", E.FakeBench(name="tinybench", eval_items=E.bench_items()))
    cfg = root / "configs"
    for sub in ("methods", "controls"):
        shutil.copytree(E.REPO_CONFIGS / sub, cfg / sub)
    shutil.copy(E.REPO_CONFIGS / "globals.toml", cfg / "globals.toml")
    (cfg / "evals").mkdir(parents=True)
    shutil.copy(E.REPO_CONFIGS / "evals" / "_defaults.toml", cfg / "evals" / "_defaults.toml")
    (cfg / "evals" / "tiny.toml").write_text(E._evals_toml())
    (cfg / "models").mkdir()
    specs = {}
    for name in ("dsv4_flash", "dsv4_pro"):
        spec = specs[name] = tm.build(name, tiny).spec
        body = {f.name: getattr(spec, f.name) for f in fields(spec) if f.name != "name"}
        body["context_max"] = 32768
        body["sampling"] = asdict(spec.sampling)
        (cfg / "models" / f"{spec.name}.toml").write_text(E.toml(body))
    (cfg / "openrouter.toml").write_text("")
    (cfg / "vllm.toml").write_text("".join(
        f'["{n}"]\nmodel = "{m}"\nport = {8100 + i}\ndevices = {d}\ngpu_memory_utilization = 0.9\n'
        f"max_model_len = 4096\ninflight = 2\nshm_gb = 1\nbuild_chunk = 64\nattempts = 1\n\n"
        for i, (n, (m, d)) in enumerate(SERVERS.items())))
    (cfg / "pairs").mkdir()
    (cfg / "pairs" / f"{PAIR}.toml").write_text(E.toml({
        "source": "tiny-dsv4_flash", "receiver": "tiny-dsv4_pro",
        "backends": {"answers": "hf", "natives": {"tiny-dsv4_flash": "hf", "tiny-dsv4_pro": "hf"},
                     "mapped": "vllm:pro-srv", "source": "vllm:flash-srv"},
        "data": {"pool": "tiny-pool-dsv4", "prompts": "tiny-prompts-dsv4"}}))
    over = E._toml_value(OVERRIDE)
    (cfg / "recipes.toml").write_text(f'[maps.kvm]\npreset = "kvlingo"\noverride = {over}\n'
                                      f'[maps.{second[0]}]\npreset = "kvlingo"\noverride = {over[:-2]}, '
                                      f'"{second[1]}" = "vllm" }}\n')
    (cfg / "pools").mkdir()
    (cfg / "pools" / "tiny.toml").write_text('[builds]\n"tiny-pool-dsv4" = "tiny-dsv4_pro"\n')
    (cfg / "pipelines").mkdir()
    pipe = cfg / "pipelines" / "tiny-dsv4.toml"
    pipe.write_text(pipeline)
    hot = paths.hot_root()
    write_pin(hot, "tiny-pool-dsv4", [{"id": f"p{i}", "family": "web", "text": E._ids(60, i)} for i in range(8)],
              provenance=POOL_PROV)
    fp = tokenizer_fingerprint(load_tokenizer(specs["dsv4_pro"], local_files_only=True))
    rows = [{"id": f"q{i}", "family": "fam", "thinking": False, "context": E._ids(14, 300 + i),
             "instruction": E._ids(3, 400 + i)} for i in range(4)]
    write_prompt_set(hot, cfg, "tiny-prompts-dsv4", rows, count_tokenizer={"cut": "t@r", "fingerprint": fp})
    dag = plan(load_context(pipe, root=cfg))
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    return dag, specs


class _Fakes:
    """In-process vLLM clients over the tiny HF models: ``VllmSource`` (stride rows during the prefill: the HF capture
    at those positions, compressor states left out; mapped prefixes: the HF prefill) and ``VllmTeacher`` (the
    receiver's final hidden states as the stage-2 teacher forward computes them)."""

    def __init__(self, specs: dict) -> None:
        self.specs = {s.name: s for s in specs.values()}
        self.calls: list[tuple[str, str]] = []

    def source(self, server, spec, **kw):  # noqa: ANN001, ANN003, ANN201 - kvt.gen.vllm_source.VllmSource
        from kvt.models import registry
        from kvt.models.base import Placement
        from kvt.models.dsv4 import STATE_SLOTS
        from kvt.stats.capture import capture_chunk
        from kvt.stats.gather import gather_slots

        a = registry.load(spec, Placement(("cpu",)), speed=E.SPEED)
        fakes, inner = self, []

        def capture_stride(ids: list[int], positions: list[int]):  # noqa: ANN202
            fakes.calls.append((server.name, "stride"))
            stride = positions[1] - positions[0] if len(positions) > 1 else 1
            assert positions == list(range(0, len(ids), stride))
            t = torch.tensor([ids])
            inner.append(1)
            try:
                with torch.no_grad():
                    got = gather_slots(a, a.capture_slots(t, stride=stride,
                                                          chunk=capture_chunk([a], (1, len(ids)), stride)))
            finally:
                inner.pop()
            return {s: per for s, per in got.items() if s not in STATE_SLOTS}

        real_prefill = a.prefill

        def prefill(ids, **kw):  # noqa: ANN001, ANN003, ANN202
            if not inner:   # a mapped-prefix capture (not the stride capture's own prefill)
                fakes.calls.append((server.name, "prefix"))
            return real_prefill(ids, **kw)

        a.capture_stride, a.prefill, a.close = capture_stride, prefill, lambda: None
        return a

    def teacher(self, server, spec=None):  # noqa: ANN001, ANN201 - kvt.gen.vllm_source.VllmTeacher
        from kvt.models import registry
        from kvt.models.base import Placement, sdpa_no_cudnn
        from kvt.train.batching import output_head

        tgt = registry.load(self.specs[server.model], Placement(("cpu",)), train=True, speed=E.SPEED)
        fakes = self

        class Teacher:
            def connect(self) -> dict:
                return {}

            def close(self) -> None:
                return None

            def hidden(self, ids: list[int], start: int) -> torch.Tensor:
                fakes.calls.append((server.name, "teacher"))
                fed: list[torch.Tensor] = []
                hook = output_head(tgt).register_forward_pre_hook(lambda _m, args: fed.append(args[0]))
                try:
                    with torch.no_grad(), sdpa_no_cudnn(), tgt.unrecorded():
                        tgt.prefill(torch.tensor([ids]), logits_to_keep=len(ids) - start)
                finally:
                    hook.remove()
                return torch.cat([f[0] for f in fed])[-(len(ids) - start):].cpu()

        return Teacher()


def test_vllm_rows_plan_and_map_equal_hf_two_phase(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import fit as fit_mod
    from kvt import paths
    from kvt.gen import vllm, vllm_source
    from kvt.pipeline.base import StepContext, StepKey
    from kvt.pipeline.dag import plan_lines
    from kvt.store.atomic import load_safetensors

    speed = replace(E.SPEED, two_phase=True)
    monkeypatch.setattr(E, "SPEED", speed)
    dag, specs = _tree(tmp_path, tiny, monkeypatch)
    cap = {k: n for k, n in dag.steps.items() if k.kind == "capture"}
    roles = {str(n.spec.args["role"]): n for n in cap.values()}
    assert sorted(roles) == ["prefixes", "sources", "targets", "teacher"]
    assert {r: n.spec.args["server_up"] for r, n in roles.items()} == {
        "targets": "pro-srv", "teacher": "pro-srv", "sources": "flash-srv", "prefixes": "flash-srv"}
    def deps(n):  # noqa: ANN001, ANN202
        return {d for d in n.deps if d.kind != "weights"}

    assert deps(roles["sources"]) == {roles["targets"].key} and deps(roles["prefixes"]) == {roles["teacher"].key}
    assert deps(roles["targets"]) == deps(roles["teacher"]) == set()
    fits = {str(n.spec.args["map"]): n for k, n in dag.steps.items() if k.kind == "fit"}
    stats = {k: n for k, n in dag.steps.items() if k.kind == "stats"}
    vstats = next(n for n in stats.values() if n.spec.args.get("servers_down"))
    assert len(stats) == 2 and deps(vstats) == {roles["targets"].key, roles["sources"].key}
    assert vstats.res.gpus == 1 and fits["kvm_vllm"].res.two_phase
    assert {roles["teacher"].key, roles["prefixes"].key, vstats.key} <= set(fits["kvm_vllm"].deps)
    assert fits["kvm_vllm"].spec.args["servers_down"] == ["flash-srv", "pro-srv"]
    assert "servers_down" not in fits["kvm"].spec.args and not any(d.kind == "capture" for d in fits["kvm"].deps)
    text = "\n".join(plan_lines(dag))
    assert "[pro-srv up] disk ~" in text and "[flash-srv up] disk ~" in text, text
    assert "[flash-srv DOWN] [pro-srv DOWN]" in text
    topo = [k for k in dag.topo() if k.kind in ("capture", "stats", "fit") and k in
            {*cap, vstats.key, fits["kvm_vllm"].key}]
    assert [str(dag.steps[k].spec.args.get("role", k.kind)) for k in topo][-2:] == ["stats", "fit"]

    fakes = _Fakes(specs)
    monkeypatch.setattr(vllm_source, "VllmSource", fakes.source)
    monkeypatch.setattr(vllm_source, "VllmTeacher", fakes.teacher)
    monkeypatch.setattr(vllm, "server_up", lambda name: True)
    loads: list[tuple[str, str]] = []
    real_load = fit_mod.Models._load

    def load(self, role):  # noqa: ANN001, ANN202
        loads.append((self.fi.name, role))
        return real_load(self, role)

    monkeypatch.setattr(fit_mod.Models, "_load", load)
    from kvt.train.batching import PairObjective

    forwards: list[bool] = []
    real_forward = PairObjective._teacher_forward

    def forward(self, ex, cfg=None):  # noqa: ANN001, ANN202
        forwards.append(bool(getattr(self.teacher, "strict", False)))
        return real_forward(self, ex, cfg)

    monkeypatch.setattr(PairObjective, "_teacher_forward", forward)
    logs: list[str] = []
    ctx = StepContext(gpus=(0,), speed=speed, hot=paths.hot_root(), durable=paths.durable_root(), attempt=1,
                      log=logs.append)
    for k in dag.topo():
        node = dag.steps[k]
        if k.kind not in ("weights", "capture", "stats", "fit"):
            continue
        node._body = None
        if not node.done():
            node.run(ctx)
            node._body = None
        assert node.done(), k
    assert not any(m == "kvm_vllm" and role == "source" for m, role in loads), loads   # the fit loads no HF source
    assert forwards and not any(forwards)   # the HF map's lazy teacher ran; the preloaded memo's never did
    assert {c for c in fakes.calls} == {("pro-srv", "stride"), ("pro-srv", "teacher"), ("flash-srv", "stride"),
                                         ("flash-srv", "prefix")}
    n_examples = 3                                   # 2 train + 1 held-out corpus docs, one teacher pass each
    assert sum(1 for c in fakes.calls if c[1] == "teacher") == n_examples
    assert sorted(str(p) for p in paths.scratch_dir().rglob("*.safetensors")) == []

    recs = {json.loads(r.read_text())["map_name"]: json.loads(r.read_text())
            for r in paths.hot("maps").glob("*/*/record.json")}
    a, b = recs["kvm"], recs["kvm_vllm"]
    assert a["run_key"] != b["run_key"] and a["stats_key"] != b["stats_key"]
    assert b["method"]["train_rows"] == "vllm" and "train_rows" not in a["method"]
    assert b["train_servers"] == {"receiver": "pro-srv", "source": "flash-srv"} and "train_servers" not in a
    moments = {p.parent.name: load_safetensors(p)[0] for p in paths.hot("stats").glob("*/*/moments.safetensors")}
    ma, mb = moments[a["stats_key"]], moments[b["stats_key"]]
    assert ma.keys() == mb.keys() and all(torch.equal(ma[n], mb[n]) for n in ma)
    assert a["stage1"]["digest"] == b["stage1"]["digest"] and a["stage1"].get("nrmse") == b["stage1"].get("nrmse")
    ca, cb = a["stage2"]["curve"], b["stage2"]["curve"]
    assert [s for s, _ in ca] == [s for s, _ in cb]
    assert [x for _, x in cb] == pytest.approx([x for _, x in ca], rel=1e-5, abs=1e-7)
    memo = list((paths.teacher_path("tiny-dsv4_pro", "x").parent).glob("vllm-*/*.safetensors"))
    assert len(memo) == n_examples
    assert StepKey("fit", f"{PAIR}/kvm_vllm") in dag.steps
